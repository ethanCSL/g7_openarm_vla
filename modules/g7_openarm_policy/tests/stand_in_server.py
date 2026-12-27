"""Speaks GR00T's protocol without a model, for tests and for trying the node in simulation.

    python modules/g7_openarm_policy/tests/stand_in_server.py --circle 0.04

Answers every observation with hands that go around a small circle from where they were first.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections.abc import Callable
from typing import Any

import msgpack
import numpy as np
import zmq

from g7_openarm_policy.client import pack, unpack

HORIZON, FPS = 40, 30.0
STATE_KEYS = [
    "left_eef", "right_eef", "left_gripper", "right_gripper", "left_arm", "right_arm",
]  # fmt: skip
Answer = Callable[[dict[str, Any]], dict[str, np.ndarray]]


def modality(cameras: list[str]) -> dict[str, dict[str, Any]]:
    eefs = ["left_eef", "right_eef", "left_gripper", "right_gripper"]
    return {
        "video": {"delta_indices": [0], "modality_keys": cameras},
        "state": {"delta_indices": [0], "modality_keys": STATE_KEYS},
        "action": {"delta_indices": list(range(HORIZON)), "modality_keys": eefs},
    }


def stay(seen: dict[str, Any]) -> dict[str, np.ndarray]:
    keys = ("left_eef", "right_eef", "left_gripper", "right_gripper")
    return {k: np.repeat(seen["state"][k], HORIZON, axis=1) for k in keys}


class Circle:
    def __init__(self, radius: float, period_s: float = 6.0) -> None:
        self._radius, self._turn, self._began = radius, 2 * np.pi / period_s, 0.0
        self._first: dict[str, np.ndarray] | None = None

    def __call__(self, seen: dict[str, Any]) -> dict[str, np.ndarray]:
        now = time.monotonic()
        if self._first is None or now - self._last > 2.0:  # a new run starts where the hands are
            self._first, self._began = stay(seen), now
        self._last = now
        angle = self._turn * (now - self._began + np.arange(HORIZON) / FPS)
        out = {k: v.copy() for k, v in self._first.items()}
        for side in ("left", "right"):
            out[f"{side}_eef"][0, :, 1] += self._radius * np.sin(angle)
            out[f"{side}_eef"][0, :, 2] += self._radius * (1 - np.cos(angle))
        return out


class StandIn:
    """``answer`` may raise (the server then reports an error) or sleep."""

    def __init__(self, answer: Answer = stay, cameras: list[str] | None = None, port: int = 0):
        self.answer, self.seen = answer, []
        self._modality = modality(cameras or ["head", "left_wrist", "right_wrist"])
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.REP)
        self._socket.setsockopt(zmq.LINGER, 0)
        self.port = port or self._socket.bind_to_random_port("tcp://127.0.0.1")
        if port:
            self._socket.bind(f"tcp://127.0.0.1:{port}")
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _reply(self, request: dict[str, Any]) -> bytes:
        if request["endpoint"] == "get_modality_config":
            config = {k: {"__ModalityConfig__": True, "as_json": json.dumps(v)}
                      for k, v in self._modality.items()}  # fmt: skip
            return msgpack.packb(config)
        self.seen.append(request["data"]["observation"])
        try:
            return pack([self.answer(self.seen[-1]), {}])
        except RuntimeError as e:
            return pack({"error": str(e)})

    def _run(self) -> None:
        while not self._stop.is_set():
            if self._socket.poll(50):
                self._socket.send(self._reply(unpack(self._socket.recv())))
        self._socket.close()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(5)
        self._context.term()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--circle", type=float, default=0.04, help="radius [m]")
    args = parser.parse_args()
    server = StandIn(Circle(args.circle), port=args.port)
    print(f"stand-in policy server on port {server.port}; no model is running", flush=True)
    threading.Event().wait()
