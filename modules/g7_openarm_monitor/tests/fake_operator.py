"""Answers like the operator console of scripts/real_vr.py, and moves nothing. Tests only."""

import os
import sys
import time

HELP = "status | home | pose N|next|prev | source NAME | wbc start | hold (wbc stop) | help | quit"
print("hardware found: driving [left arm, right arm]", flush=True)
time.sleep(0.5)
print(HELP, flush=True)
mode, source = "HOLD", "vr"
while True:
    print("g7> ", end="", flush=True)
    line = sys.stdin.readline()
    if not line or line.strip() == "quit":
        break
    match line.split():
        case ["status"]:
            print(
                f"{mode} | source={source} (ready) | WBC age=- | feedback=fresh | "
                "last stop=operator hold"
            )
        case ["hold"]:
            mode = "HOLD"
            print(mode)
        case ["home"]:
            mode = "HOME"
            print(mode)
        case ["wbc", "start"]:
            mode = "TRACKING"
            print("WAITING for fresh tracking commands")
        case ["drive", *_]:
            print(line.strip())
        case ["source", source]:
            print(f"Selected {source}. ready")
time.sleep(float(os.environ.get("G7_PRETENDED_QUIT_S", "0")))  # as the arms come to rest
print("stopped", flush=True)
