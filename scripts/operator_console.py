"""Interactive controller launcher. Only the parent reads the operator's terminal."""

import importlib
import multiprocessing as mp
import os
import select
import signal
import sys
import time
import uuid
from pathlib import Path

from g7_openarm_config.config import Topics
from g7_openarm_utils.layout import LEFT_ARM_ENABLED, RIGHT_ARM_ENABLED

HELP = (
    "status | home | pose N|next|prev | poses FILE | source NAME | wbc start | hold (wbc stop) "
    "| help | quit"
)
POSE_HELP = (
    "pose N | pose next | pose prev: step the arms through optitrack_poses.toml "
    "(0 = initial_pos); poses FILE: use another pose list; hold stops a move at any time"
)


def _worker(module, function, kwargs, log):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with open(log, "w", buffering=1) as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
        getattr(importlib.import_module(module), function)(**kwargs)


def _stop(process):
    if process is None:
        return
    if process.is_alive():
        process.terminate()
    process.join(3)
    if process.is_alive():
        process.kill()
        process.join()


def keyboard_source(target_topic, joy_topic, ready, axes):
    """Line-mode keyboard drive. A pulse expires even if the console stalls."""
    from control_base import KEY_AXES, KEY_HOLD_S

    from g7_openarm_config import dds_config
    from g7_openarm_idl import VRJoy
    from g7_openarm_mujoco.mujoco_node import load_hand_default_pose
    from g7_openarm_utils import ChannelFactoryInitialize, build_pub

    ChannelFactoryInitialize(dds_config.domain_id, dds_config.interface)
    target = load_hand_default_pose()
    targets = build_pub(target_topic, type(target))
    joys = build_pub(joy_topic, VRJoy)
    ready.set()
    while True:
        with axes.get_lock():
            key, timestamp = axes[:]
        joy = VRJoy(0.0, 0.0, 0.0, 0.0)
        if key and time.monotonic() - timestamp < KEY_HOLD_S:
            field, direction = KEY_AXES[chr(int(key))]
            setattr(joy, field, 0.5 * direction)
        joys.Write(joy)
        targets.Write(target)
        time.sleep(0.02)


class Console:
    def __init__(self, sim, remote, replay):
        self.ctx = mp.get_context("spawn")
        session = uuid.uuid4().hex
        self.prefix = Topics.operator_prefix(session)
        self.logdir = Path("logs/operator") / session
        self.logdir.mkdir(parents=True)
        self.sim, self.remote, self.replay = sim, remote, replay
        self.display = self.ctx.Array("c", 16)
        self.display.value = b"mujoco"
        self.run_number = self.ctx.Value("q", 0)
        self.axes = self.ctx.Array("d", [0, 0])
        self.generation = 0
        self.selected = None
        self.posing = False  # a `pose` move is running; report when it ends
        self.provider = None
        self.wbc = None
        self.core = []
        self.mujoco_ready = self.ctx.Event()
        self.ready = self.mujoco_ready
        self.failure = ""
        self.base_only = not (LEFT_ARM_ENABLED or RIGHT_ARM_ENABLED)
        self.sources = ("vr", "keyboard") if self.base_only else ("mujoco", "vr")
        if LEFT_ARM_ENABLED and RIGHT_ARM_ENABLED and not remote:
            self.sources += ("hommi",)

    def spawn(self, name, module, function="main", **kwargs):
        log = self.logdir / f"{name}.log"
        p = self.ctx.Process(name=name, target=_worker, args=(module, function, kwargs, log))
        p.start()
        return p

    def boot(self):
        if not self.sim and not self.remote:
            self.core.append(self.spawn("hardware", "g7_openarm_hardware.hardware_node"))
        self.core.append(
            self.spawn(
                "mujoco",
                "g7_openarm_mujoco.mujoco_node",
                is_sim=self.sim,
                target_topic=Topics.operator_target(self.prefix, "mujoco"),
                display_source=self.display,
                operator_prefix=self.prefix,
                ready=self.mujoco_ready,
            )
        )
        self.core.append(self.spawn("odom", "g7_openarm_state_estimator.odom_node"))
        self.pipe, child = self.ctx.Pipe()
        try:
            self.core.append(
                self.spawn(
                    "lowlevel",
                    "g7_openarm_lowlevel.lowlevel_node",
                    operator=child,
                    prefix=self.prefix,
                )
            )
        finally:
            child.close()
        deadline = time.monotonic() + 45
        self.pipe.send(("status", 0))
        while not self.pipe.poll(0.1):
            self.check_core()
            if time.monotonic() >= deadline:
                raise RuntimeError("lowlevel startup timed out")
        self.pipe.recv()

    def check_core(self):
        for p in self.core:
            if not p.is_alive():
                raise RuntimeError(
                    f"{p.name} exited ({p.exitcode}), see {self.logdir}/{p.name}.log"
                )

    def request(self, command, argument=None):
        self.pipe.send((command, argument))
        if not self.pipe.poll(2):
            raise RuntimeError("lowlevel did not acknowledge " + command)
        return self.pipe.recv()

    def pose_info(self):
        """(mode, dict): the lowlevel's pose stepper (file, count, state, goal, reached,
        blocked, message, arrival_deg); the dict is empty before any pose list loaded."""
        mode, info, *_ = self.request("pose_info")
        return mode, info

    def use_poses(self, path):
        """Hold, then step through another pose list; returns an error text or ""."""
        self.halt("new pose list")
        _, _, _, error, _ = self.request("pose_file", str(path))
        return error

    def halt(self, reason="operator hold"):
        self.posing = False
        mode, _, _, error, _ = self.request("hold", reason)
        if error or mode != "HOLD":
            raise RuntimeError("lowlevel did not enter HOLD")
        self.stop_tracking()

    def stop_tracking(self):
        self.run_number.value = 0
        with self.axes.get_lock():
            self.axes[:] = (0, 0)
        _stop(self.wbc)
        self.wbc = None

    def select(self, name):
        if name not in self.sources:
            print("Available sources:", ", ".join(self.sources))
            return
        self.halt("source selection")
        _stop(self.provider)
        self.provider = None
        self.failure = ""
        self.selected = name
        self.display.value = name.encode("ascii")
        self.ready = self.mujoco_ready if name == "mujoco" else self.ctx.Event()
        if name == "hommi":
            self.provider = self.spawn(
                name,
                "g7_openarm_hommi.hommi_node",
                camera_kind="simulation" if self.sim else "realsense",
                replay=self.replay,
                target_topic=Topics.operator_target(self.prefix, "hommi"),
                run_number=self.run_number,
                ready=self.ready,
            )
        elif name in ("vr", "keyboard"):
            kwargs = dict(
                target_topic=Topics.operator_target(self.prefix, name),
                joy_topic=Topics.operator_joy(self.prefix),
                ready=self.ready,
            )
            if name == "keyboard":
                self.provider = self.spawn(
                    name, "operator_console", "keyboard_source", axes=self.axes, **kwargs
                )
            elif self.base_only:
                self.provider = self.spawn(name, "real_base", "run_vr_joy", **kwargs)
            else:
                self.provider = self.spawn(name, "g7_openarm_vr.vr_node", **kwargs)
        print(f"Selected {name}. {self.readiness()}")

    def readiness(self):
        if self.failure:
            return self.failure
        return "ready" if self.ready.is_set() else "waiting for device/model"

    def check_workers(self):
        self.check_core()
        if self.provider and not self.provider.is_alive():
            log = self.logdir / f"{self.selected}.log"
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 2048))
                tail = stream.read().decode(errors="replace").strip().splitlines()
            detail = tail[-1] if tail else f"exit {self.provider.exitcode}"
            self.failure = f"source failed: {detail} (see {log})"
            self.halt("source failed")
            self.provider.join()
            self.provider = None
            print(self.failure, flush=True)
        if self.posing:
            mode, reason, *_ = self.request("status")
            if mode != "POSE":
                self.posing = False
                print(f"{mode} ({reason})", flush=True)
        if self.wbc:
            if not self.wbc.is_alive():
                self.halt("WBC exited")
                print(f"WBC exited, see {self.logdir}/wbc.log", flush=True)
            else:
                mode, reason, *_ = self.request("status")
                if mode == "HOLD":
                    self.stop_tracking()
                    print(f"HOLD ({reason})", flush=True)

    def execute(self, line):
        match line.lower().split():
            case ["quit"] | ["exit"]:
                return False
            case ["help"]:
                print(HELP, "| sources:", ", ".join(self.sources))
                if self.base_only:
                    print("keyboard source: drive w/s/a/d/q/e (one timed pulse)")
                else:
                    print(POSE_HELP)
            case ["source", name]:
                self.select(name)
            case ["status"]:
                mode, reason, age, _, feedback = self.request("status")
                elapsed = "-" if age is None else f"{age * 1000:.0f} ms"
                print(
                    f"{mode} | source={self.selected} ({self.readiness()}) | "
                    f"WBC age={elapsed} | feedback={'fresh' if feedback else 'waiting'} | "
                    f"last stop={reason}"
                )
            case ["hold"] | ["wbc", "stop"]:
                self.halt()
                print("HOLD")
            case ["home"] if not self.base_only:
                self.halt()
                mode, _, _, error, _ = self.request("home")
                print(error or mode)
            case ["pose", target] if not self.base_only:
                self.halt()
                argument = int(target) if target.isdigit() else target
                mode, reason, _, error, _ = self.request("pose", argument)
                print(error or f"{mode}: {reason}")
                self.posing = not error
            case ["pose"] if not self.base_only:
                print(POSE_HELP)
            case ["poses", path] if not self.base_only:
                error = self.use_poses(path)
                print(error or f"HOLD; pose N now steps through {path}")
            case ["wbc", "start"]:
                if self.failure or not self.ready.is_set():
                    print(self.readiness())
                elif self.wbc:
                    print("WBC already started")
                else:
                    self.generation += 1
                    _, _, _, error, _ = self.request("start", self.generation)
                    if error:
                        print(error)
                    else:
                        self.run_number.value = self.generation
                        self.wbc = self.spawn(
                            "wbc",
                            "g7_openarm_wbc.wbc_node",
                            is_vr=self.selected in ("vr", "keyboard"),
                            log_tracking=not self.sim or self.selected == "hommi",
                            target_topic=Topics.operator_target(self.prefix, self.selected),
                            joy_topic=Topics.operator_joy(self.prefix),
                            command_topic=Topics.operator_wbc(self.prefix),
                            generation=self.generation,
                        )
                        print("WAITING for fresh tracking commands")
            case ["drive", key] if (
                self.selected == "keyboard" and self.wbc and key in tuple("wsadqe")
            ):
                with self.axes.get_lock():
                    self.axes[:] = (ord(key), time.monotonic())
            case []:
                pass
            case _:
                print("Command unavailable. Type help.")
        return True

    def close(self):
        try:
            if (
                hasattr(self, "pipe")
                and self.core
                and self.core[-1].name == "lowlevel"
                and self.core[-1].is_alive()
            ):
                self.halt()
        finally:
            self.run_number.value = 0
            for p in (self.wbc, self.provider, *reversed(self.core)):
                _stop(p)
            if hasattr(self, "pipe"):
                self.pipe.close()


def run_console(*, sim, source, remote=False, replay=None):
    console = Console(sim, remote, replay)
    print(f"Operator console starting. Logs: {console.logdir}", flush=True)
    pending = b""

    def shutdown(_signal, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, shutdown)
    try:
        if source not in console.sources:
            raise SystemExit(
                f"{source} unavailable for this configuration. "
                f"Available sources: {', '.join(console.sources)}"
            )
        console.boot()
        console.select(source)
        print(HELP, flush=True)
        prompt = True
        while True:
            console.check_workers()
            if prompt:
                print("g7> ", end="", flush=True)
                prompt = False
            if b"\n" not in pending:
                readable, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not readable:
                    continue
                chunk = os.read(sys.stdin.fileno(), 4096)
                if not chunk:
                    if pending:
                        console.execute(pending.decode(errors="replace"))
                    break
                pending += chunk
                continue
            line, pending = pending.split(b"\n", 1)
            if not console.execute(line.decode(errors="replace")):
                break
            prompt = True
    except KeyboardInterrupt:
        pass
    finally:
        try:
            console.close()
        finally:
            signal.signal(signal.SIGTERM, previous)
