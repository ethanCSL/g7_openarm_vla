"""Measure the gripper motors (motor 8 of each arm) to calibrate the gripper width.

Shows the position the hardware node reads from each gripper motor (send id
0x08, reply id 0x18 on [hardware] left_arm_can / right_arm_can), which is the
value [hardware] left/right_gripper_open and _close in config.toml are written
in, next to the openness the current config gives it.

Each arm is read one of two ways:
  listen  the hardware node is running (scripts/real.py, real_robot.py, ...):
          only its motor 8 replies are read, nothing is sent on the bus.
  poll    nothing else drives the bus: motor 8 is asked for its state (Damiao
          refresh 0x7FF .. 0xCC), which does not enable, move or configure it.
By default (--mode auto) an arm is listened to when its motor 8 already talks.

Move both grippers fully open and press o, fully closed and press c, then q:
the config lines are printed, and with --write they replace the four values
in config.toml (the old file is kept as config.toml.bak-gripper-<time>).
The hardware node reads config.toml when it starts: restart it afterwards.

    uv run scripts/measure_gripper.py
    uv run scripts/measure_gripper.py --disable    # free both grippers to move by hand
    uv run scripts/measure_gripper.py --write
"""

from __future__ import annotations

import argparse
import re
import select
import shutil
import socket
import struct
import sys
import termios
import time
import tomllib
import tty
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.toml"

GRIPPER_INDEX = 7  # 8th motor on an arm bus, see hardware_node.bus_config
SEND_ID = 0x08
RECV_ID = 0x18
MASTER_ID = 0x7FF  # Damiao refresh / register frames
PMAX, VMAX, TMAX = 12.5, 30.0, 10.0  # DM4310 limits (damiao_can MotorType.DM4310)

CAN_SFF_MASK = 0x7FF
CANFD_BRS = 0x01
CAN_FRAME = struct.Struct("=IB3x8s")  # struct can_frame
CANFD_FRAME = struct.Struct("=IBBBB64s")  # struct canfd_frame

REFRESH = bytes([SEND_ID & 0xFF, (SEND_ID >> 8) & 0xFF, 0xCC, 0, 0, 0, 0, 0])
DISABLE = bytes([0xFF] * 7 + [0xFD])

STATES = {
    0x0: "disabled",
    0x1: "enabled",
    0x8: "ERR over-voltage",
    0x9: "ERR under-voltage",
    0xA: "ERR over-current",
    0xB: "ERR MOS over-temp",
    0xC: "ERR rotor over-temp",
    0xD: "ERR comm lost",
    0xE: "ERR overload",
}

STALE_AFTER = 0.5  # s without a reply before an arm shows NO REPLY
MIN_TRAVEL = 0.2  # rad an arm must move before its min/max are suggested


@dataclass
class Arm:
    name: str
    iface: str
    offset: float  # [hardware] <arm>_arm_offset[7], added like Motor.get_position()
    open_q: float  # current config
    close_q: float
    sock: socket.socket
    mode: str = "listen"
    q: float | None = None
    dq: float = 0.0
    tau: float = 0.0
    state: int | None = None
    t_mos: int = 0
    last_rx: float = 0.0
    q_min: float | None = None
    q_max: float | None = None
    rec_open: float | None = None
    rec_close: float | None = None
    window_requests: int = 0
    window_replies: int = 0

    def openness(self, q: float) -> float:
        """Openness under the current config, not clipped (gripper.motor_to_openness)."""
        return (q - self.close_q) / (self.open_q - self.close_q)

    def suggestion(self) -> tuple[float | None, float | None, str]:
        """(open, close, source) to put in config.toml."""
        if self.rec_open is not None or self.rec_close is not None:
            return self.rec_open, self.rec_close, "recorded with o/c"
        if self.q_min is None or self.q_max is None or self.q_max - self.q_min < MIN_TRAVEL:
            return None, None, "not measured (press o/c or move the gripper)"
        if self.open_q > self.close_q:
            return self.q_max, self.q_min, "min/max seen, direction from the current config"
        return self.q_min, self.q_max, "min/max seen, direction from the current config"


def load_hardware(path: Path) -> dict:
    with path.open("rb") as f:
        return tomllib.load(f)["hardware"]


def open_socket(iface: str, fd: bool) -> socket.socket:
    state_file = Path(f"/sys/class/net/{iface}/operstate")
    if not state_file.exists():
        raise SystemExit(f"{iface}: no such interface. Is the USB-CAN adapter plugged in?")
    if state_file.read_text().strip().lower() not in ("up", "unknown"):
        raise SystemExit(f"{iface} is down: bring it up with `uv run scripts/open_canfd.py`")

    sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    if fd:
        sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FD_FRAMES, 1)
    # Only standard data frames from the gripper motor.
    mask = CAN_SFF_MASK | socket.CAN_EFF_FLAG | socket.CAN_RTR_FLAG
    sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, struct.pack("=II", RECV_ID, mask))
    sock.bind((iface,))
    sock.setblocking(False)
    return sock


def send(arm: Arm, can_id: int, data: bytes, fd: bool) -> None:
    if fd:
        frame = CANFD_FRAME.pack(can_id, len(data), CANFD_BRS, 0, 0, data)
    else:
        frame = CAN_FRAME.pack(can_id, len(data), data)
    try:
        arm.sock.send(frame)
    except OSError as exc:  # e.g. ENOBUFS when nothing acknowledges on the bus
        print(f"\r\n{arm.iface}: send failed: {exc}", file=sys.stderr)


def unpack_uint(x: int, lo: float, hi: float, bits: int) -> float:
    return x / ((1 << bits) - 1) * (hi - lo) + lo


def drain(arm: Arm, now: float) -> None:
    while True:
        try:
            raw = arm.sock.recv(CANFD_FRAME.size)
        except BlockingIOError:
            return
        if len(raw) == CANFD_FRAME.size:
            can_id, length, _flags, _r0, _r1, payload = CANFD_FRAME.unpack(raw)
        else:
            can_id, length, payload = CAN_FRAME.unpack(raw)
        data = payload[:length]
        if (can_id & CAN_SFF_MASK) != RECV_ID or len(data) < 8:
            continue

        # Damiao state reply, decoded like CanPacketDecoder::parse_motor_state_data.
        raw_q = unpack_uint((data[1] << 8) | data[2], -PMAX, PMAX, 16)
        arm.q = raw_q + arm.offset
        arm.dq = unpack_uint((data[3] << 4) | (data[4] >> 4), -VMAX, VMAX, 12)
        arm.tau = unpack_uint(((data[4] & 0xF) << 8) | data[5], -TMAX, TMAX, 12)
        arm.state = data[0] >> 4
        arm.t_mos = data[6]
        arm.last_rx = now
        arm.window_replies += 1
        arm.q_min = arm.q if arm.q_min is None else min(arm.q_min, arm.q)
        arm.q_max = arm.q if arm.q_max is None else max(arm.q_max, arm.q)


def fmt(value: float | None, width: int = 8) -> str:
    return f"{value:+{width}.3f}" if value is not None else "---".rjust(width)


def status_line(arm: Arm, now: float) -> str:
    head = f"{arm.name:<5} {arm.iface:<9} {arm.mode:<6}"
    if arm.q is None or now - arm.last_rx > STALE_AFTER:
        return f"{head} NO REPLY from motor 0x{SEND_ID:02X} (powered? on this bus?)"
    state = STATES.get(arm.state, f"state 0x{arm.state:X}")
    return (
        f"{head} q {arm.q:+8.4f} rad  openness {arm.openness(arm.q):6.3f}  "
        f"tau {arm.tau:+5.2f}  {state:<9} | min {fmt(arm.q_min)} max {fmt(arm.q_max)} "
        f"| open {fmt(arm.rec_open)} close {fmt(arm.rec_close)}"
    )


def record(arms: list[Arm], which: str, now: float) -> str:
    notes = []
    for arm in arms:
        if arm.q is None or now - arm.last_rx > STALE_AFTER:
            notes.append(f"{arm.name}: no reply, not recorded")
            continue
        setattr(arm, f"rec_{which}", arm.q)
        notes.append(f"{arm.name} {which} = {arm.q:+.4f}")
    return "; ".join(notes)


def summary(arms: list[Arm]) -> list[tuple[str, float]]:
    """Print the measurements and config lines; return the recorded values to write."""
    print("\nGripper motor 8 positions [rad], as the hardware node reads them:")
    print(
        f"{'':6}{'last':>9}{'min':>9}{'max':>9}{'rec open':>10}{'rec close':>10}"
        f"   current config open / close"
    )
    for arm in arms:
        print(
            f"{arm.name:<6}{fmt(arm.q, 9)}{fmt(arm.q_min, 9)}{fmt(arm.q_max, 9)}"
            f"{fmt(arm.rec_open, 10)}{fmt(arm.rec_close, 10)}"
            f"   {arm.open_q:+.3f} / {arm.close_q:+.3f}"
        )

    print("\n[hardware] lines for config.toml:")
    to_write: list[tuple[str, float]] = []
    for arm in arms:
        open_q, close_q, source = arm.suggestion()
        for key, value in (
            (f"{arm.name}_gripper_open", open_q),
            (f"{arm.name}_gripper_close", close_q),
        ):
            text = f"{value:.3f}" if value is not None else "(unchanged)"
            print(f"{key:<20}= {text:>7}   # {source}")
            if value is not None and source == "recorded with o/c":
                to_write.append((key, value))
        if open_q is not None and close_q is not None and abs(open_q - close_q) < MIN_TRAVEL:
            gap = abs(open_q - close_q)
            print(f"  warning: {arm.name} open and close are only {gap:.3f} rad apart")
    return to_write


def write_config(path: Path, values: list[tuple[str, float]]) -> None:
    if not values:
        print("\n--write: nothing recorded with o/c, config.toml unchanged.")
        return
    text = path.read_text()
    for key, value in values:
        pattern = re.compile(rf"^(\s*{key}\s*=\s*)([-+]?[0-9.eE+-]+)", re.MULTILINE)
        match = pattern.search(text)
        if match is None:
            raise SystemExit(f"--write: {key} not found in {path}, nothing written")
        print(f"  {key}: {match.group(2)} -> {value:.3f}")
        text = f"{text[: match.start(2)]}{value:.3f}{text[match.end(2) :]}"
    backup = path.with_name(f"{path.name}.bak-gripper-{datetime.now():%Y%m%d-%H%M%S}")
    shutil.copy2(path, backup)
    path.write_text(text)
    print(f"Wrote {path} (previous version: {backup.name}). Restart the hardware node to use it.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[2:]),
    )
    parser.add_argument("--arm", choices=("both", "left", "right"), default="both")
    parser.add_argument("--mode", choices=("auto", "listen", "poll"), default="auto")
    parser.add_argument("--hz", type=float, default=50.0, help="poll rate (default 50)")
    parser.add_argument(
        "--disable",
        action="store_true",
        help="disable motor 8 (only the gripper) on polled arms so it moves freely by hand",
    )
    parser.add_argument("--write", action="store_true", help="write the o/c values to config.toml")
    parser.add_argument("--duration", type=float, default=0.0, help="stop after N s (0: until q)")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()

    hw = load_hardware(args.config)
    fd = bool(hw["can_fd"])
    names = ("left", "right") if args.arm == "both" else (args.arm,)
    arms = [
        Arm(
            name=name,
            iface=hw[f"{name}_arm_can"],
            offset=float(hw[f"{name}_arm_offset"][GRIPPER_INDEX]),
            open_q=float(hw[f"{name}_gripper_open"]),
            close_q=float(hw[f"{name}_gripper_close"]),
            sock=open_socket(hw[f"{name}_arm_can"], fd),
        )
        for name in names
    ]

    # Who is talking already? A running hardware node refreshes motor 8 every cycle.
    time.sleep(0.3)
    now = time.monotonic()
    for arm in arms:
        drain(arm, now)
        busy = arm.window_replies > 0
        arm.mode = args.mode if args.mode != "auto" else ("listen" if busy else "poll")
        if arm.mode == "poll" and busy:
            raise SystemExit(
                f"{arm.iface}: motor 8 is already being polled (hardware node running?). "
                "Use --mode listen or stop it first."
            )
        arm.window_replies = 0
        print(
            f"{arm.name}: {arm.iface}, {arm.mode} "
            f"({'hardware node is driving this bus' if busy else 'bus is quiet'})"
        )

    if args.disable:
        for arm in arms:
            if arm.mode != "poll":
                print(f"{arm.name}: not disabled, the hardware node drives {arm.iface}")
                continue
            send(arm, SEND_ID, DISABLE, fd)
            print(f"{arm.name}: disabled gripper motor 0x{SEND_ID:02X} only, arm joints untouched")

    interactive = sys.stdin.isatty()
    old_term = None
    if interactive:
        old_term = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        print("keys: o = record open   c = record closed   r = reset min/max   q = quit\n")
    else:
        print("stdin is not a terminal: printing only, stop with Ctrl+C or --duration\n")

    period = 1.0 / args.hz
    start = next_poll = last_draw = last_window = time.monotonic()
    drawn = 0
    message = ""
    try:
        while True:
            now = time.monotonic()
            if args.duration and now - start >= args.duration:
                break
            if now >= next_poll:
                for arm in arms:
                    if arm.mode == "poll":
                        send(arm, MASTER_ID, REFRESH, fd)
                        arm.window_requests += 1
                next_poll += period
                if next_poll < now:
                    next_poll = now + period

            readable, _, _ = select.select(
                [arm.sock for arm in arms] + ([sys.stdin] if interactive else []),
                [],
                [],
                max(0.0, min(next_poll - time.monotonic(), 0.05)),
            )
            now = time.monotonic()
            for arm in arms:
                drain(arm, now)

            if interactive and sys.stdin in readable:
                key = sys.stdin.read(1).lower()
                if key == "q":
                    break
                if key == "o":
                    message = "recorded OPEN: " + record(arms, "open", now)
                elif key == "c":
                    message = "recorded CLOSE: " + record(arms, "close", now)
                elif key == "r":
                    for arm in arms:
                        arm.q_min = arm.q_max = arm.q
                    message = "min/max reset"

            # Someone else started polling a bus we poll: stop sending on it.
            if now - last_window >= 1.0:
                for arm in arms:
                    if arm.mode == "poll" and arm.window_replies > arm.window_requests + 20:
                        arm.mode = "listen"
                        message = f"{arm.iface}: another process polls motor 8, now only listening"
                    arm.window_requests = arm.window_replies = 0
                last_window = now

            if now - last_draw >= (0.1 if interactive else 0.5):
                last_draw = now
                lines = [status_line(arm, now) for arm in arms]
                if interactive:
                    lines.append(message)
                    if drawn:
                        sys.stdout.write(f"\033[{drawn}F")
                    sys.stdout.write("".join(f"\033[2K{line}\n" for line in lines))
                    drawn = len(lines)
                else:
                    sys.stdout.write("".join(f"{line}\n" for line in lines))
                sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        if old_term is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_term)
        for arm in arms:
            arm.sock.close()

    to_write = summary(arms)
    if args.write:
        write_config(args.config, to_write)


if __name__ == "__main__":
    main()
