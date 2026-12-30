"""Plays the day in the lab, command by command, and checks what comes out.

Every chain starts its own programs and stops them again. What it checks against is lab.toml:
the joint errors, the base's tilt and the parts are known here, which they never are in the lab.
"""

from __future__ import annotations

import csv
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import numpy as np

from .byhand import SECONDS, begin
from .lab import ARMS, load, set_faults
from .setup import MOTIVE_DOMAIN, REPOSITORY, environment, replace
from .terminals import Failed, Page, Terminal, wait_for
from .world import Truth

LAUNCH = ["ros2", "launch", "mocap_optitrack_driver", "optitrack2.launch.py"]
SHAKEN = 85  # %, tracked: hands that shake as they press cost a trial this much and no more
NEAR_DEG = 0.6  # a fitted joint error this close to the real one is good


class Day:
    def __init__(self, folder: Path, trials: int = 1) -> None:
        self.folder, self.trials = folder.resolve(), trials
        self.lab, self.env = load(self.folder), environment(self.folder)
        self.controller, self.thor = self.folder / "controller", self.folder / "thor"
        self.problems: list[str] = []

    def note(self, good: bool, text: str) -> bool:
        print(f"  {'ok ' if good else 'BAD'} {text}", flush=True)
        if not good:
            self.problems.append(text)
        return good

    # ------------------------------------------------------------- programs

    @contextmanager
    def terminal(self, name: str, command: list[str], at: Path | None = None, **env: str):
        one = Terminal(name, command, at or self.controller, self.env | env)
        try:
            yield one
        finally:
            one.stop()

    @contextmanager
    def robot(self) -> Iterator[Terminal]:
        with self.terminal("robot", ["scripts/real_robot.py"], self.thor) as one:
            one.expect("rt/lowcmd waiting", 40)
            yield one

    @contextmanager
    def cameras(self) -> Iterator[Terminal]:
        """They are plugged into Thor. Here both computers are one, so it is told which it is."""
        command = ["scripts/task_monitor.py", "cameras", "--serve"]
        with self.terminal("cameras", command, self.thor) as one:
            one.expect("waiting for the console", 40)
            yield one

    @contextmanager
    def driver(self) -> Iterator[Terminal]:
        with self.terminal("driver", LAUNCH, ROS_DOMAIN_ID=str(MOTIVE_DOMAIN)) as one:
            one.expect("PRETENDED|activ", 20)
            yield one

    @contextmanager
    def arms(self) -> Iterator[Terminal]:
        """scripts/real.py, homed: the prompt a person types `pose next` at."""
        with self.terminal("arms", ["scripts/real.py", "--remote-hardware"]) as one:
            one.expect(r"status \| home", 60)
            time.sleep(2.0)
            self.say(one, "home", "default pose reached", 60)
            yield one

    @contextmanager
    def page(self) -> Iterator[Page]:
        """The operator console, and the end of the arms' programs that its page started."""
        with self.terminal("console", ["scripts/task_monitor.py", "console"]) as one:
            found = one.expect(r"(http://\S+)/#key=(\S+)", 40)
            page = Page(found[1], found[2])
            try:
                yield page
            finally:
                try:
                    for name in ("arms", "robot"):
                        self.end(page, name)
                except Failed as e:
                    self._end_robot(str(e))

    @staticmethod
    def end(page: Page, name: str) -> None:
        """Stopping takes a while, and the page only shows when it is done."""
        if page.program(name)["state"] == "running":
            page.must("stop", program=name)
        ended = lambda: page.program(name)["state"] in ("off", "failed")  # noqa: E731
        wait_for(f"the end of {name}", 40, ended)

    @contextmanager
    def console(self) -> Iterator[Page]:
        """The operator console with everything started from its page, and the Quest."""
        quest = [sys.executable, "-m", "g7_openarm_rehearsal.quest"]
        with self.cameras(), self.page() as page, self.terminal("quest", quest):
            for program in ("robot", "mocap", "cameras"):
                page.must("start", program=program)
            self.wait_for_streams(page, ("state", *self.parts))
            page.must("start", program="arms")
            wait_for("the arms", 60, lambda: self.status(page).get("ready") == "ready")
            yield page

    @staticmethod
    def wait_for_streams(page: Page, names: tuple[str, ...]) -> None:
        streams = lambda: page.snap["streams"]  # noqa: E731
        good = lambda: all(streams().get(n, {}).get("level") == 0 for n in names)  # noqa: E731
        wait_for("the streams", 40, good)

    def _end_robot(self, problem: str) -> None:
        """A robot that is left over would be a second one for the next that starts."""
        print(f"      stopping the robot: {problem}", flush=True)
        with suppress(OSError, ValueError):
            os.kill(int((self.thor / "logs/console/robot.pid").read_text()), signal.SIGKILL)

    @property
    def contact(self) -> list[str]:
        """scripts/contact_data.py with the settings of the task."""
        file = "contact_data.toml" if self.lab.task == "bolt" else f"contact_{self.lab.task}.toml"
        return ["scripts/contact_data.py", "--config", file]

    @property
    def parts(self) -> tuple[str, str]:
        return self.lab.kind["fixed"], self.lab.kind["moving"]

    @staticmethod
    def status(page: Page) -> dict[str, str]:
        return page.program("arms").get("status") or {}

    def quest(self) -> dict[str, str]:
        """What the pretended person is doing."""
        return json.loads((self.folder / "quest.json").read_text())

    def hand_over(self, page: Page) -> None:
        """`home`, then `wbc start`, as before every trial: the elbows wander while the hands
        work, and a trial that begins with bent wrists ends at a joint's limit. The hands go
        apart first, by hand: `home` moves every joint straight there, through whatever is in
        the way."""
        wait_for("the hands apart", 30, lambda: self.quest()["phase"] == "rest")
        page.must("arms", command="home")
        time.sleep(1.0)
        # The reason of the last stop stays while the arms follow: the mode tells which it is.
        home = {"mode": "HOLD", "stop": "default pose reached"}
        stood = lambda: home.items() <= self.status(page).items()  # noqa: E731
        try:
            wait_for("home", 60, stood)
        except Failed as e:
            raise Failed(f"{e}; the arms say: {' / '.join(page.output('arms')[-6:])}") from e
        page.must("arms", command="wbc start")
        wait_for("wbc", 20, lambda: self.status(page).get("mode") == "TRACKING")

    def say(self, arms: Terminal, line: str, answer: str, seconds: float) -> None:
        """Type it, then ask for the status until it says the answer."""
        arms.say(line)
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            time.sleep(0.5)
            seen = len(arms.lines)
            arms.say("status")
            time.sleep(0.3)
            if arms.find(answer, max(seen - 1, 0)):
                return
        raise Failed(f"`{line}`: no {answer!r} within {seconds:.0f} s: {arms.lines[-2:]}")

    def run(self, name: str, *command: str, seconds: float = 120.0) -> list[str]:
        """A command that ends by itself. Fails when it does."""
        one = Terminal(name, [*command], self.controller, self.env)
        try:
            code = one.finish(seconds)
        finally:
            one.stop(signal.SIGTERM)
        if code:
            raise Failed(f"{' '.join(command)}: code {code}: {' / '.join(one.lines[-3:])}")
        return one.lines

    def errors_left(self) -> dict[str, np.ndarray]:
        """True minus reported joint angle [deg] with Thor's config.toml as it is now."""
        zeros = self.folder / "zeros.json"
        if not zeros.exists():
            return {arm: np.degrees(self.lab.zero_error[arm]) for arm in ARMS}
        true = json.loads(zeros.read_text())
        hardware = tomllib.loads((self.thor / "config.toml").read_text())["hardware"]
        out = {}
        for arm in ARMS:
            offset = np.array(hardware[f"{arm}_arm_offset"][:7])
            direction = np.array(hardware[f"{arm}_arm_direction"][:7])
            out[arm] = np.degrees(direction * (np.array(true[arm]) - offset))
        return out

    def correct(self, lines: list[str]) -> None:
        """Type the printed <arm>_arm_offset into both computers' config.toml."""
        for arm in ARMS:
            name = f"{arm}_arm_offset"
            new = next((x for x in lines if re.match(rf"\s*{name}\s*=", x)), None)
            if new is None:
                raise Failed(f"no {name} is printed")
            for computer in (self.thor, self.controller):
                file = computer / "config.toml"
                value = new.split("=", 1)[1].strip()
                file.write_text(replace(file.read_text(), "hardware", name, value))

    def forget_zeros(self) -> None:
        """Both config.toml as on the first day, with the joints' zeros off."""
        self.correct((REPOSITORY / "config.toml").read_text().splitlines())


def newest(folder: Path, pattern: str) -> Path:
    found = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not found:
        raise Failed(f"no {pattern} in {folder}")
    return found[-1]


# ------------------------------------------------------------------- chains


def still_poses(day: Day, count: int) -> list[str]:
    """`optitrack.py static` while the arms go through the first poses of the list."""
    with day.robot(), day.driver(), day.arms() as arms:
        command = ["scripts/optitrack.py", "static", "--auto", "--no-live"]
        with day.terminal("static", command) as static:
            time.sleep(6.0)
            for k in range(1, count + 1):
                day.say(arms, "pose next", rf"reached pose {k}/", 60)
                static.expect(rf"captured pose #{k} ", 25)
            static.say("q")
            static.finish(60)
    return static.lines


def poses(day: Day, count: int = 28) -> None:
    """Still poses with OptiTrack: where the markers sit, and the joints' zeros."""
    still_poses(day, count)
    zeros(day)


def zeros(day: Day) -> None:
    """The joints' zeros from the newest still poses, typed into config.toml."""
    recorded = newest(day.controller / "logs" / "optitrack", "*-static.csv")
    before = day.errors_left()
    solve = ["scripts/optitrack.py", "solve", str(recorded.relative_to(day.controller))]
    lines = day.run("solve", *solve, "--joint-offsets", "--no-plots")
    for arm in ARMS:
        found = next(re.findall(r"J(\d) +([+-][\d.]+)", x) for x in lines if f"{arm}: J2" in x)
        off = max(abs(float(v) - before[arm][int(j) - 1]) for j, v in found)
        day.note(off < NEAR_DEG, f"{arm} joint zeros found, at worst {off:.2f} deg off")
    day.correct(lines)
    left = max(np.abs(v[1:6]).max() for v in day.errors_left().values())
    day.note(left < NEAR_DEG, f"after typing them into config.toml: {left:.2f} deg left")


def again(day: Day) -> None:
    """Still poses once more with the corrected zeros: the calibration that is used."""
    lines = still_poses(day, 12)
    for arm in ARMS:
        pattern = rf"\[{arm}\] 12 samples .* rms ([\d.]+) mm"
        apart = next(float(m[1]) for x in lines if (m := re.search(pattern, x)))
        day.note(apart < 3.0, f"{arm} hand: OptiTrack and joint angles {apart} mm apart")


def guided(day: Day) -> None:
    """Both calibrations from the console's page: the joints' zeros, then markers that moved."""
    state = lambda: page.console["calibration"]  # noqa: E731

    def calibrated(poses: int) -> dict:
        page.must("calibrate", what="begin", poses=poses)
        over = lambda: state()["phase"] in ("review", "idle", "paused")  # noqa: E731
        time.sleep(1.0)
        wait_for("the calibration", 90 + 15 * poses, over, 0.5)
        if state()["phase"] != "review":
            raise Failed(f"the calibration: {state()['message']}")
        found = state()["result"]
        seen = ", ".join(f"{arm} {e['mm']} mm" for arm, e in found["arms"].items())
        print(f"      {found['poses']} poses, {seen}, moved {found['moved']}", flush=True)
        return found

    def apart() -> float:
        """OptiTrack against the joint angles, as the page shows it now."""
        time.sleep(1.0)
        return max((v or [np.inf])[0] for v in page.snap["feed"]["off"].values())

    def restarted() -> None:
        page.must("start", program="robot")
        Day.wait_for_streams(page, ("state",))

    day.forget_zeros()  # an earlier chain may have corrected them
    with day.page() as page:
        restarted()
        found = calibrated(28)
        day.note(found["zeros"]["verdict"] == "off", f"the zeros: {found['zeros']['verdict']}")
        page.must("calibrate", what="zeros")
        run = subprocess.run(["bash", "-c", state()["zeros_command"]], capture_output=True)
        print(f"      on Thor: {run.stdout.decode().strip()}", flush=True)
        left = max(np.abs(v[1:6]).max() for v in day.errors_left().values())
        day.note(left < NEAR_DEG, f"with the zeros written on both computers: {left:.2f} deg left")
        for name in ("arms", "robot"):
            Day.end(page, name)
        restarted()

        found = calibrated(28)
        day.note(found["zeros"]["verdict"] == "fine", f"again: {found['zeros']['verdict']}")
        page.must("calibrate", what="accept")
        day.note(apart() < 3.0, f"OptiTrack and joint angles {apart()} mm apart")

        in_use = day.controller / "logs" / "optitrack" / "calibration.json"
        unmoved = in_use.read_text()
        configs = [(c / "config.toml").read_text() for c in (day.controller, day.thor)]
        set_faults(day.folder, {"moved": ["openarm_right"]})
        day.note(apart() > 10.0, f"after a knock against the right markers: {apart()} mm")
        found = calibrated(12)
        far = {body: v[0] for body, v in found["moved"].items()}
        day.note(abs(far.pop("right") - 15.0) < 2.0 > max(far.values()), "15 mm is found")
        page.must("calibrate", what="accept")
        day.note(apart() < 3.0, f"calibrated again: {apart()} mm")
        same = configs == [(c / "config.toml").read_text() for c in (day.controller, day.thor)]
        day.note(same, "neither config.toml was touched for the markers")
    in_use.write_text(unmoved)  # the next chain finds the markers where they were


def sweep(day: Day) -> None:
    """One joint at a time: the joints' zeros from gravity, with the tilt a level showed."""
    tilt = [str(v) for v in day.lab.base_tilt]
    with day.robot():
        time.sleep(1.0)
        command = ["scripts/joint_sweep.py", "run", "--remote-hardware", "--yes", "--tilt", *tilt]
        lines = day.run("sweep", *command, seconds=600)
    true = day.errors_left()
    for line in lines:
        if m := re.match(r"\s*(left|right)\s+J(\d)\s+([+-][\d.]+) \+-([\d.]+)", line):
            arm, j, found, std = m[1], int(m[2]), float(m[3]), float(m[4])
            off = abs(found - true[arm][j - 1])
            day.note(off < max(4 * std, NEAR_DEG), f"{arm} J{j}: {off:.2f} deg off, says {std:.2f}")


def parts(day: Day) -> None:
    """The two parts put together by hand: their axes, and where the thread starts."""
    first = "threaded" if day.lab.kind["kind"] == "helix" else "inserted"
    with day.driver():
        for what in (first, "touch"):
            with day.terminal(what, [*day.contact, "record", what]) as one:
                one.expect(r"Enter: start", 30)
                time.sleep(2.0)
                begin(day.folder, what)
                time.sleep(0.5)  # it starts still
                one.say("")
                one.expect("RECORDING", 5)
                time.sleep(SECONDS[what] - 0.5)
                one.say("")
                one.expect("saved", 20)
                one.say("q")
                one.finish(20)
    kept = day.controller / "logs" / "contact" / "calibration"
    recordings = [str(newest(kept, f"{what}-*.npz")) for what in (first, "touch")]
    lines = day.run("calibrate", *day.contact, "calibrate", recordings[0], "--touch", recordings[1])
    print("\n".join(f"      {line}" for line in lines))
    day.note(not any("WARNING" in line for line in lines), "calibration of the parts")


def weights(day: Day) -> None:
    """Known weights hung on a gripper: how far it gives way per newton, and what motors say."""
    files = []
    with day.robot(), day.driver(), day.arms():
        for kg in (0.0, 0.1, 0.2, 0.3, 0.5, 0.0):
            set_faults(day.folder, {"weight": ["right", str(kg)]} if kg else {})
            time.sleep(3.0)
            told = ["--set", "arm=right", "--set", f"kg={kg}", "--seconds", "4"]
            with day.terminal("weight", [*day.contact, "record", "weight", *told]) as one:
                one.expect(r"Enter: start", 30)
                time.sleep(1.5)
                one.say("")
                one.expect("saved", 20)
                one.say("q")
                one.finish(20)
            files.append(str(newest(day.controller / "logs/contact/calibration", "weight-*.npz")))
    lines = day.run(
        "weights", *day.contact, "weights", *files, "--tilt", *map(str, day.lab.base_tilt)
    )
    print("\n".join(f"      {line}" for line in lines))
    told = next(float(m[1]) for x in lines if (m := re.search(r"torques give (\d+)%", x)))
    day.note(abs(told - 100) < 15, f"the motors tell {told:.0f}% of the weight")


def trials(day: Day) -> None:
    """The console from its page: arms homed, handed to the Quest, and trials recorded."""
    recordings = day.controller / "logs" / "recordings"
    with day.console() as page:
        day.hand_over(page)
        begun = time.time()
        settings = {
            "task": f"rehearse {day.lab.task}",
            "trials": day.trials,
            "trial_s": 90,
            "reset_s": 60,
        }
        page.must("begin", settings=settings)
        until = time.monotonic() + 130 * day.trials
        session = lambda: page.console["session"]  # noqa: E731
        while time.monotonic() < until:
            time.sleep(0.2)
            if session()["phase"] == "idle" and session()["done"] >= day.trials:
                break
            if session()["phase"] == "reset":
                day.hand_over(page)
                page.must("next")
                wait_for("the next trial", 20, lambda: session()["phase"] == "recording")
            if session()["phase"] == "recording" and day.quest()["phase"] == "done":
                page.do("next")
                time.sleep(1.0)
        day.note(session()["done"] >= day.trials, f"{session()['done']} trials recorded")
        for trial in page.console["trials"][-day.trials :]:
            for problem in trial.get("problems") or []:
                text = f"{trial.get('trial')}: {problem}"
                if (seen := re.search(r"tracked (\d+)%", problem)) and int(seen[1]) >= SHAKEN:
                    print(f"      {text} (frames in which the pressed hands shake)", flush=True)
                else:
                    day.note(False, text)
        wait_for("the videos from Thor", 90, lambda: not (page.console["far"] or {}).get("copying"))
    new = [p for p in recordings.glob("*.npz") if p.stat().st_mtime > begun]
    day.note(len(new) == day.trials, f"{len(new)} files in {recordings}")
    for path in new:
        _films(day, path)


def _films(day: Day, trial: Path) -> None:
    """Whether every camera's video is here, and covers the time of the arms' signals."""
    from g7_openarm_contact.recording import load as load_recording
    from g7_openarm_monitor.task.cameras import NAMES

    state = load_recording(trial, every_body=True).state.t
    for name in NAMES:
        film = trial.parent / "video" / trial.stem / f"{name}.mp4"
        if not day.note(film.exists(), f"{name}: a video"):
            continue
        with film.with_suffix(".csv").open() as f:
            t = [float(row["arrived_s"]) for row in csv.DictReader(f)]
        off = t[0] - state[0], t[-1] - state[-1]
        good = max(map(abs, off)) < 1.0
        day.note(good, f"{name}: begins {off[0]:+.2f} s and ends {off[1]:+.2f} s off the arms")


def data(day: Day) -> None:
    """The recordings to labelled trials and training data."""
    raw = sorted((day.controller / "logs" / "recordings").glob("*.npz"))
    if not raw:
        raise Failed("nothing recorded yet: run `trials` first")
    lines = day.run("process", *day.contact, "process", *map(str, raw), "--plots", seconds=300)
    print("\n".join(f"      {line}" for line in lines))
    done = sum(" success " in line for line in lines)
    # A hand that shakes as it lets go can pull the part out again, and then it is no success.
    day.note(2 * done >= len(raw) > 0, f"{done} of {len(raw)} trials labelled a success")
    lines = day.run("dataset", *day.contact, "dataset")
    print("\n".join(f"      {line}" for line in lines))


def broken(day: Day) -> list[tuple[str, dict[str, list[str]], str]]:
    """What breaks in the middle of a trial, and what the trial must say of it."""
    return [
        ("nothing", {}, ""),
        ("a rigid body hidden", {"untracked": [day.parts[1]]}, day.parts[1]),
        ("a camera unplugged", {"camera": [day.lab.cameras[1]]}, "camera"),
        ("the Quest silent", {"quest": ["on"]}, "sent nothing"),
        ("Thor silent", {"robot": ["on"]}, "arms stopped"),
    ]


def faults(day: Day) -> None:
    """What can go wrong while recording: the trial must say so, and the next one work."""
    session = lambda: page.console["session"]  # noqa: E731
    settings = {"task": "rehearse faults", "trials": 1, "trial_s": 14, "reset_s": 3}

    def one(fault: dict[str, list[str]]) -> list[str]:
        """A short trial with something broken from its 5th to its 8th second."""
        kept = len(page.console["trials"])
        page.must("begin", settings=settings)
        wait_for("recording", 30, lambda: session()["phase"] == "recording")
        time.sleep(5.0)
        set_faults(day.folder, fault)
        time.sleep(3.0)
        alerts = [a["code"] for a in page.snap["alerts"]]
        set_faults(day.folder, {})
        wait_for("the trial's end", 40, lambda: session()["phase"] == "idle")
        print(f"      the page meanwhile: {', '.join(alerts) or 'nothing'}")
        if len(page.console["trials"]) == kept:
            raise Failed(f"no trial was kept: {session()['message']}")
        # Rates are this computer's fault, not the program's.
        said = page.console["trials"][-1].get("problems") or []
        return [text for text in said if " Hz" not in text]

    with day.console() as page:
        for name, fault, words in broken(day):
            day.hand_over(page)
            said = one(fault)
            day.note(
                any(words in text for text in said) if words else not said,
                f"{name}: the trial says {said or 'nothing'}",
            )
        day.hand_over(page)
        # Hidden from the start: refused, by name, and it goes on once the body is seen.
        for kind in ("untracked", "unlisted"):
            set_faults(day.folder, {kind: [day.parts[1]]})
            time.sleep(4.0)
            page.do("begin", settings=settings)
            wait_for("the refusal", 40, lambda: session()["phase"] == "reset")
            message = session()["message"] or {}
            named = day.parts[1] in (message.get("missing") or {})
            day.note(named, f"{kind} {day.parts[1]} at the start: {message}")
            set_faults(day.folder, {})
            time.sleep(3.0)
            page.must("next")
            wait_for("recording", 30, lambda: session()["phase"] == "recording")
            page.must("finish")
            wait_for("the trial's end", 40, lambda: session()["phase"] == "idle")
            day.note(True, "mended: it records again")


class Driving:
    """The keys that a person holds on the page, and where that really takes the base."""

    def __init__(self, page: Page) -> None:
        self.page, self.beat = page, None
        self.track: list[tuple[float, np.ndarray]] = []  # time, x y yaw [m, rad]
        self.hands: list[np.ndarray] = []  # both, in base_link [m]
        self._over = threading.Event()
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        truth = Truth("watch")
        while not self._over.is_set():
            if told := truth.next():
                self.track.append((time.monotonic(), np.array(told["base"])))
                self.hands.append(np.array([told["hands"][arm][:3] for arm in ARMS]))
        truth.close()

    def close(self) -> None:
        self._over.set()
        time.sleep(0.6)

    def phase(self) -> str:
        return self.page.console["drive"]["phase"]

    def press(self, what: str, phase: str, seconds: float) -> None:
        self.page.must("drive", what=what, page="rehearsal")
        wait_for(f"{what}: {phase}", seconds, lambda: self.phase() == phase, 0.05)

    def say(self, keys: str, speed: str = "slow", page: str = "rehearsal") -> None:
        self.beat = self.page.keys(page=page, keys=keys, speed=speed, beat=self.beat)["beat"]

    def hold(self, keys: str, seconds: float, speed: str = "slow", let_go: bool = True) -> None:
        """``let_go`` False: the page dies with the keys held."""
        self.beat = None
        self.say("")
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            self.say(keys, speed)
            time.sleep(0.1)
        if let_go:
            self.say("")

    def go(self, keys: str, seconds: float, **more: Any) -> tuple[np.ndarray, float]:
        """How far it went in its own view of the start [m, m, rad], and how long it still
        rolled once the last word was said [s]."""
        x, y, yaw = self.track[-1][1]
        self.hold(keys, seconds, **more)
        said = time.monotonic()
        time.sleep(1.2)
        t = np.array([t for t, _ in self.track])
        places = np.array([p for _, p in self.track])
        moving = np.abs(np.gradient(places, axis=0)).max(axis=1) > 2e-5  # 2 mm/s
        still = t[np.flatnonzero(moving)[-1]] - said if moving.any() else 0.0
        dx, dy, turned = places[-1] - (x, y, yaw)
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([c * dx + s * dy, c * dy - s * dx, turned]), max(still, 0.0)


def drive(day: Day) -> None:
    """The base from the page's keyboard, with Thor in base-only and with the arms held."""

    def told(way: np.ndarray, still: float) -> str:
        ahead, left, turned = 100 * way[0], 100 * way[1], np.degrees(way[2])
        return f"{ahead:.1f} cm ahead, {left:.1f} left, {turned:.1f} deg, rolled on {still:.2f} s"

    def expect(base: Driving, keys: str, wanted: tuple[float, float, float], **more: Any) -> None:
        way, still = base.go(keys, 2.0, **more)
        # Two seconds at full speed, less while it speeds up and the wheels turn.
        full = np.array(wanted) * (0.02, 0.02, np.pi / 90)
        along, size = float(way @ full), float(full @ full)
        aside = np.abs(way - along / size * full) if size else np.abs(way)
        good = bool(size) and 0.7 < along / size < 1.15 and aside[:2].max() < 0.01
        day.note(good and aside[2] < 0.05 and still < 0.6, f"{keys} {told(way, still)}")

    with day.page() as page:
        set_faults(day.folder, {"imu": ["on"]})
        page.must("start", program="robot", options={"mode": "base-only"})
        wait_for("the refusal", 20, lambda: page.program("robot")["state"] in ("failed", "off"))
        why = " ".join(page.output("robot"))
        day.note("Xsens MTi" in why, "without the IMU real_robot.py says so and does not start")
        problem = page.do("drive", what="begin", page="rehearsal")
        day.note("Thor" in problem, f"and the page does not begin: {problem}")
        set_faults(day.folder, {})

        page.must("start", program="robot", options={"mode": "base-only"})
        wait_for("the base", 30, lambda: page.snap.get("drives") == ["base"])
        day.note(page.snap["arms"] is None, "Thor drives the base alone")
        base = Driving(page)
        try:
            begun = time.monotonic()
            base.press("begin", "driving", 90)
            day.note(True, f"ready to drive after {time.monotonic() - begun:.0f} s")
            expect(base, "w", (5, 0, 0))
            expect(base, "d", (0, -5, 0))
            expect(base, "q", (0, 0, 11.46))
            expect(base, "sa", (-7.07, 7.07, 0), speed="fast")
            shown, real = page.console["drive"]["moved"], base.track[-1][1]
            apart = 100 * float(np.linalg.norm(np.array(shown[:2]) - real[:2]))
            day.note(apart < 1.0, f"the page shows where it is, {apart:.1f} cm off")

            way, still = base.go("w", 1.0, speed="fast", let_go=False)
            day.note(still < 0.9, f"the page dies with W held: {told(way, still)}")
            old, base.beat = base.beat, None
            time.sleep(0.7)
            before = base.track[-1][1]
            page.keys(page="rehearsal", keys="w", speed="fast", beat=old)
            page.keys(page="another", keys="w", speed="fast", beat=page.keys()["beat"])
            time.sleep(0.8)
            far = 1000 * float(np.abs(base.track[-1][1] - before).max())
            day.note(far < 0.1, f"a late request and another page's move nothing: {far:.2f} mm")

            page.must("arms", command="hold")
            way, _ = base.go("w", 1.0)
            day.note(base.phase() == "held" and np.abs(way).max() < 1e-3, "H: it stays held")
            base.press("go", "driving", 60)
            expect(base, "e", (0, 0, -11.46))
            wait_for("holding when left alone", 14, lambda: base.phase() == "held")
            day.note(page.console["drive"]["message"] == {"code": "alone"}, "left alone: held")
            base.press("end", "idle", 40)
            day.note(page.program("arms")["state"] == "off", "ended, and its program too")
        finally:
            base.close()
        Day.end(page, "robot")

        with day.terminal("robot-wbc", ["scripts/real_robot.py"], day.thor, G7_CONTROL_MODE="wbc"):
            wait_for("base and arms", 40, lambda: len(page.snap.get("drives") or ()) == 3)
            base = Driving(page)
            try:
                base.press("begin", "driving", 90)
                time.sleep(1.0)
                since = len(base.hands)
                expect(base, "w", (10, 0, 0), speed="fast")
                expect(base, "q", (0, 0, 22.9), speed="fast")
                hands = np.array(base.hands[since:])
                far = 1000 * float(np.linalg.norm(hands - hands[0], axis=2).max())
                day.note(far < 10.0, f"arms held: the hands moved {far:.1f} mm against the base")
                base.press("end", "idle", 40)
            finally:
                base.close()


CHAINS: dict[str, Callable[[Day], None]] = {
    "poses": poses,
    "again": again,
    "guided": guided,
    "sweep": sweep,
    "parts": parts,
    "weights": weights,
    "trials": trials,
    "data": data,
    "faults": faults,
    "drive": drive,
}


def run(folder: Path, names: list[str], trials: int) -> int:
    day = Day(folder, trials)
    set_faults(day.folder, {})
    for name in names or CHAINS:
        chain = CHAINS[name]
        print(f"{name}: {(chain.__doc__ or '').splitlines()[0]}", flush=True)
        begun = time.monotonic()
        try:
            chain(day)
        except Failed as e:
            day.note(False, str(e))
        finally:
            set_faults(day.folder, {})
        print(f"  {time.monotonic() - begun:.0f} s", flush=True)
    print("\n".join(["", *(day.problems or ["everything did what the instructions say"])]))
    return 1 if day.problems else 0
