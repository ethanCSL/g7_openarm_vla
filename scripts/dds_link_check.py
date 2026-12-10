"""Watch rt/lowstate from the hardware and report its rate and every gap.

For checking the DDS link between the robot computer and this one, e.g. after
switching to unicast ([dds] peers in config.toml):

    G7_DDS_INTERFACE=enx7cc2c65314b0 uv run scripts/dds_link_check.py --minutes 10

It only subscribes; it sends nothing to the robot and can run next to real.py.
Every second it prints the rate; every gap longer than --gap-ms is printed
when it ends, with how many hardware ticks it skipped:

- ticks skipped (> 1): messages were sent but did not arrive (the network)
- no ticks skipped: the hardware loop itself paused

Exit code 0 when messages arrived the whole time without a gap, else 1.
"""

from __future__ import annotations

import argparse
import threading
import time

TICK_MASK = 0xFFFFFFFF


class LinkStats:
    def __init__(self, gap_s: float) -> None:
        self.gap_s = gap_s
        self.lock = threading.Lock()
        self.count = 0
        self.first: float | None = None
        self.last: float | None = None
        self.last_tick: int | None = None
        self.lost_ticks = 0
        self.max_gap = 0.0
        self.gaps: list[tuple[float, float, int]] = []  # (start, length, ticks skipped)

    def on_message(self, tick: int) -> None:
        now = time.monotonic()
        with self.lock:
            if self.last is not None:
                gap = now - self.last
                self.max_gap = max(self.max_gap, gap)
                skipped = (tick - self.last_tick) & TICK_MASK if self.last_tick is not None else 0
                if 1 < skipped < 1_000_000:
                    self.lost_ticks += skipped - 1
                if gap > self.gap_s:
                    self.gaps.append((self.last, gap, skipped))
                    print(
                        f"  GAP {gap * 1000:.0f} ms ({skipped} ticks): "
                        + ("messages lost on the way" if skipped > 1 else "the hardware paused"),
                        flush=True,
                    )
            else:
                self.first = now
            self.last = now
            self.last_tick = tick
            self.count += 1

    def snapshot(self) -> tuple[int, float | None, float | None]:
        with self.lock:
            return self.count, self.first, self.last


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minutes", type=float, default=10.0, help="how long (default 10)")
    parser.add_argument(
        "--gap-ms", type=float, default=50.0, help="report gaps longer than this (default 50)"
    )
    parser.add_argument("--topic", default="rt/lowstate", help="HGLowState_ topic")
    args = parser.parse_args()

    from unitree_sdk2py.idl.default import HGLowState_

    from g7_openarm_config import dds_config
    from g7_openarm_utils import ChannelFactoryInitialize, build_sub

    ChannelFactoryInitialize(dds_config.domain_id, dds_config.interface)
    stats = LinkStats(args.gap_ms / 1000.0)
    sub = build_sub(args.topic, HGLowState_, lambda msg: stats.on_message(int(msg.tick)))
    print(f"listening to {args.topic} for {args.minutes:g} min (Ctrl-C stops)", flush=True)

    start = time.monotonic()
    end = start + args.minutes * 60.0
    previous = 0
    try:
        while time.monotonic() < end:
            time.sleep(1.0)
            count, first, last = stats.snapshot()
            now = time.monotonic()
            if first is None:
                print(f"{now - start:6.0f} s  nothing received yet", flush=True)
                continue
            silent = now - last
            line = f"{now - start:6.0f} s  {count - previous:4d} Hz  total {count}"
            if silent > args.gap_ms / 1000.0:
                line += f"  SILENT for {silent:.1f} s"
            print(line, flush=True)
            previous = count
    except KeyboardInterrupt:
        pass
    finally:
        if sub is not None:
            sub.Close()

    count, first, last = stats.snapshot()
    now = time.monotonic()
    print()
    if first is None:
        where = f"{dds_config.interface}, domain {dds_config.domain_id}"
        print(f"FAIL: no {args.topic} at all ({where})")
        raise SystemExit(1)
    span = max(last - first, 1e-9)
    tail = now - last
    print(
        f"{count} messages in {span:.0f} s ({(count - 1) / span:.1f} Hz), "
        f"longest gap {stats.max_gap * 1000:.0f} ms, {len(stats.gaps)} gaps > {args.gap_ms:g} ms, "
        f"{stats.lost_ticks} ticks never arrived"
    )
    for t0, length, skipped in stats.gaps:
        print(f"  at {t0 - start:7.1f} s: {length * 1000:.0f} ms, {skipped} ticks")
    if tail > args.gap_ms / 1000.0:
        print(f"  and nothing for the last {tail:.1f} s")
    ok = not stats.gaps and tail <= args.gap_ms / 1000.0
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
