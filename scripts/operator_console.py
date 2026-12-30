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
from g7_openarm_utils.layout import BASE_ENABLED, LEFT_ARM_ENABLED, RIGHT_ARM_ENABLED

HELP = "status | home | pose N|next|prev | source NAME | wbc start | hold (wbc stop) | help | quit"
POSE_HELP = (
    "pose N | pose next | pose prev: step the arms through optitrack_poses.toml "
    "(0 = initial_pos); hold stops a move at any time"
)

RESIDUAL_MODES = ("shadow", "guard", "live")  # g7_openarm_residual_rl.robot.MODES
RESIDUAL_OUTCOMES = ("unknown", "success", "failure", "time")  # ... .finetune.OUTCOMES
RESIDUAL_HELP = (
    "residual SETUP.toml AXIS.json [NET.pt]: put the residual correction between the source and "
    "the WBC (starts in shadow) | residual shadow|guard|live [SCALE 0..1] | residual off\n"
    "residual success|failure|time: end this run and write into its log how it went"
)

DRIVE_KEYS = "wsadqe"
KEY_HOLD_S = 0.6  # length of one `drive` pulse
# `drive KEYS SHARE` says which keys are held, over and over: this long after the last time the
# base stops, whatever happened to whoever says it.
HELD_FOR_S = 0.3
DRIVE_HELP = (
    "keyboard source: drive w/s/a/d/q/e (one timed pulse) | drive KEYS SHARE (all the keys held "
    f"now, for {HELD_FOR_S:g} s, at a share 0..1 of the joystick) | drive - (no key)"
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


def keyboard_source(target_topic, joy_topic, ready, held):
    """Drives as the keys in ``held`` say: (bits of DRIVE_KEYS, share of the joystick, until
    when). They expire even if the console stalls."""
    from g7_openarm_config import dds_config
    from g7_openarm_idl import VRJoy
    from g7_openarm_mujoco.mujoco_node import load_hand_default_pose
    from g7_openarm_utils import ChannelFactoryInitialize, build_pub
    from g7_openarm_vr.keyboard_joy import joystick

    ChannelFactoryInitialize(dds_config.domain_id, dds_config.interface)
    target = load_hand_default_pose()
    targets = build_pub(target_topic, type(target))
    joys = build_pub(joy_topic, VRJoy)
    ready.set()
    while True:
        with held.get_lock():
            bits, share, until = held[:]
        keys = [key for i, key in enumerate(DRIVE_KEYS) if int(bits) >> i & 1]
        joys.Write(VRJoy(**joystick(keys if time.monotonic() < until else "", share)))
        targets.Write(target)
        time.sleep(0.02)


class Console:
    def __init__(self, sim, remote, replay, *, pose_file=None, pose_speed=None):
        self.ctx = mp.get_context("spawn")
        # The lowlevel's `pose` list and speed for this run (None: its defaults).
        self.pose_options = {
            key: value
            for key, value in (("pose_file", pose_file), ("pose_speed", pose_speed))
            if value is not None
        }
        session = uuid.uuid4().hex
        self.prefix = Topics.operator_prefix(session)
        self.logdir = Path("logs/operator") / session
        self.logdir.mkdir(parents=True)
        self.sim, self.remote, self.replay = sim, remote, replay
        self.display = self.ctx.Array("c", 16)
        self.display.value = b"mujoco"
        self.run_number = self.ctx.Value("q", 0)
        self.held = self.ctx.Array("d", [0, 0, 0])  # keys: see keyboard_source
        self.generation = 0
        self.selected = None
        self.posing = False  # a `pose` move is running; report when it ends
        self.provider = None
        self.wbc = None
        # Residual correction between the source and the WBC (g7_openarm_residual_rl.node).
        self.residual, self.residual_files = None, []
        self.residual_mode = self.ctx.Value("i", 0)
        self.residual_scale = self.ctx.Value("d", 0.0)
        self.residual_outcome = self.ctx.Value("i", 0)
        self.residual_ready = self.ctx.Event()
        self.core = []
        self.mujoco_ready = self.ctx.Event()
        self.ready = self.mujoco_ready
        self.failure = ""
        self.base_only = not (LEFT_ARM_ENABLED or RIGHT_ARM_ENABLED)
        self.sources = ("vr", "keyboard") if self.base_only else ("mujoco", "vr")
        if BASE_ENABLED and not self.base_only:
            self.sources += ("keyboard",)
        if LEFT_ARM_ENABLED and RIGHT_ARM_ENABLED and not remote:
            self.sources += ("hommi",)
        if LEFT_ARM_ENABLED and RIGHT_ARM_ENABLED:
            self.sources += ("policy",)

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
                    **self.pose_options,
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

    def halt(self, reason="operator hold"):
        self.posing = False
        mode, _, _, error, _ = self.request("hold", reason)
        if error or mode != "HOLD":
            raise RuntimeError("lowlevel did not enter HOLD")
        self.stop_tracking()

    def hold_keys(self, keys, share=0.0, seconds=0.0):
        """What the keyboard source sends from now on, for this long."""
        bits = sum(1 << DRIVE_KEYS.index(key) for key in set(keys))
        with self.held.get_lock():
            self.held[:] = (bits, share, time.monotonic() + seconds)

    def drive(self, words):
        match words:
            case ["-"]:
                self.hold_keys("")
            case [key] if len(key) == 1 and key in DRIVE_KEYS:
                self.hold_keys(key, 0.5, KEY_HOLD_S)
            case [keys, share] if set(keys) <= set(DRIVE_KEYS):
                try:
                    share = float(share)
                except ValueError:
                    share = -1.0
                if 0.0 <= share <= 1.0:
                    self.hold_keys(keys, share, HELD_FOR_S)
                else:
                    print("The share of the joystick is between 0 and 1")
            case _:
                print(DRIVE_HELP)

    def stop_tracking(self):
        self.run_number.value = 0
        self.hold_keys("")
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
        elif name == "policy":
            self.provider = self.spawn(
                name,
                "g7_openarm_policy.node",
                fake_cameras=self.sim,
                target_topic=Topics.operator_target(self.prefix, "policy"),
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
                    name, "operator_console", "keyboard_source", held=self.held, **kwargs
                )
            elif self.base_only:
                self.provider = self.spawn(name, "real_base", "run_vr_joy", **kwargs)
            else:
                self.provider = self.spawn(
                    name,
                    "g7_openarm_vr.vr_node",
                    run_number=self.run_number,
                    command_topic=Topics.operator_wbc(self.prefix),
                    **kwargs,
                )
        self.start_residual()
        print(f"Selected {name}. {self.readiness()}")

    def readiness(self):
        if self.failure:
            return self.failure
        if self.residual_files and not self.residual_ready.is_set():
            return "waiting for the residual correction"
        return "ready" if self.ready.is_set() else "waiting for device/model"

    def set_residual(self, words):
        """Everything after `residual`; the arms are on hold whenever something changes."""
        if len(words) == 1 and words[0] in RESIDUAL_OUTCOMES[1:]:
            running = bool(self.wbc and self.residual)
            if running:
                self.residual_outcome.value = RESIDUAL_OUTCOMES.index(words[0])
            self.halt("residual correction")
            print(f"HOLD, this run: {words[0]}" if running else "no run to say that of")
            return
        self.halt("residual correction")
        if words == ["off"]:
            self.residual_files = []
            self.start_residual()
        elif words and words[0] in RESIDUAL_MODES:
            scale = float(words[1]) if len(words) > 1 else self.residual_scale.value
            if not 0.0 <= scale <= 1.0:
                print("The scale is a share between 0 and 1")
                return
            if words[0] == "live" and len(self.residual_files) < 3:
                print("live needs a network: residual SETUP.toml AXIS.json NET.pt")
                return
            self.residual_mode.value = RESIDUAL_MODES.index(words[0])
            self.residual_scale.value = scale
        elif len(words) in (2, 3):
            if missing := [name for name in words if not Path(name).is_file()]:
                print("No such file:", ", ".join(missing))
                return
            self.residual_files = words
            self.residual_mode.value, self.residual_scale.value = 0, 0.25
            self.start_residual()
        elif words:
            print(RESIDUAL_HELP)
            return
        print(self.residual_state())

    def residual_state(self):
        if not self.residual_files:
            return "residual correction off"
        mode, scale = RESIDUAL_MODES[self.residual_mode.value], self.residual_scale.value
        return f"residual correction {mode}, scale {scale:g}: {' '.join(self.residual_files)}"

    def start_residual(self):
        _stop(self.residual)
        self.residual = None
        self.residual_ready = self.ctx.Event()
        if not self.residual_files:
            return
        setup, axis, *net = self.residual_files
        self.residual = self.spawn(
            "residual",
            "g7_openarm_residual_rl.node",
            setup=setup,
            axis=axis,
            net=net[0] if net else None,
            policy_topic=Topics.operator_target(self.prefix, self.selected),
            target_topic=Topics.operator_target(self.prefix, "residual"),
            mode=self.residual_mode,
            scale=self.residual_scale,
            run_number=self.run_number,
            ready=self.residual_ready,
            logs=str(self.logdir / "residual"),
            outcome=self.residual_outcome,
        )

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
        if self.residual and not self.residual.is_alive():
            self.halt("residual correction failed")
            self.residual.join()
            self.residual, self.residual_files = None, []
            print(f"residual correction failed, see {self.logdir}/residual.log", flush=True)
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
                if "keyboard" in self.sources:
                    print(DRIVE_HELP)
                if not self.base_only:
                    print(POSE_HELP)
                    print(RESIDUAL_HELP)
            case ["residual", *_] if not self.base_only:
                self.set_residual(line.split()[1:])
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
                if self.residual_files:
                    print(self.residual_state())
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
            case ["wbc", "start"]:
                if self.failure or self.readiness() != "ready":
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
                            # Keyboard driving: the arms ride along with the base.
                            track_target=self.selected != "keyboard",
                            log_tracking=not self.sim or self.selected in ("hommi", "policy"),
                            target_topic=Topics.operator_target(
                                self.prefix, "residual" if self.residual else self.selected
                            ),
                            joy_topic=Topics.operator_joy(self.prefix),
                            command_topic=Topics.operator_wbc(self.prefix),
                            generation=self.generation,
                        )
                        print("WAITING for fresh tracking commands")
            case ["drive", *words] if self.selected == "keyboard":
                if self.wbc:
                    self.drive(words)
                elif len(words) != 2 and words != ["-"]:  # those come many times a second
                    print("The base does not drive now: wbc start")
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
            for p in (self.wbc, self.residual, self.provider, *reversed(self.core)):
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
