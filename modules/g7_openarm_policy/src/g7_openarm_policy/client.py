"""Talks to a GR00T policy server (gr00t/eval/run_gr00t_server.py) without GR00T installed.

The model runs in its own environment, on Thor or on a computer with a larger GPU; this side
needs only ZeroMQ and msgpack. The wire format is GR00T's MsgSerializer: msgpack, with arrays
as ``{nd, type, kind, shape, data}``. Arrays of objects would be unpickled, so they are refused.
"""

from __future__ import annotations

import json
from typing import Any

import msgpack
import numpy as np
import zmq


def _encode(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            raise TypeError(f"cannot send an array of {value.dtype}")
        return {
            b"nd": True,
            b"type": value.dtype.str,
            b"kind": b"",
            b"shape": value.shape,
            b"data": value.tobytes(),
        }
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot send {type(value).__name__}")


def _decode(value: dict[Any, Any]) -> Any:
    if b"nd" in value:
        dtype = np.dtype(value[b"type"])
        if dtype.kind not in "biuf":
            raise ValueError(f"refused an array of {dtype}")
        array = np.frombuffer(value[b"data"], dtype)
        return array.reshape(value[b"shape"]) if value[b"nd"] else array[0]
    if "__ModalityConfig__" in value:
        config = value["as_json"]
        return json.loads(config) if isinstance(config, str) else config
    return value


def pack(message: Any) -> bytes:
    return msgpack.packb(message, default=_encode)


def unpack(data: bytes) -> Any:
    return msgpack.unpackb(data, object_hook=_decode, raw=False, strict_map_key=False)


class ServerError(RuntimeError):
    """The server answered, but not with an action."""


class PolicyClient:
    """One request at a time; a request without an answer raises TimeoutError."""

    def __init__(self, host: str, port: int, timeout_s: float = 5.0) -> None:
        self.address = f"tcp://{host}:{port}"
        self._timeout_ms = round(timeout_s * 1000)
        self._context = zmq.Context()
        self._socket = self._connect()

    def _connect(self) -> zmq.Socket[bytes]:
        socket = self._context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, self._timeout_ms)
        socket.setsockopt(zmq.SNDTIMEO, self._timeout_ms)
        socket.connect(self.address)
        return socket

    def call(self, endpoint: str, **data: Any) -> Any:
        request: dict[str, Any] = {"endpoint": endpoint}
        if data:
            request["data"] = data
        try:
            self._socket.send(pack(request))
            answer = unpack(self._socket.recv())
        except zmq.Again as e:
            # A REQ socket that got no answer cannot be used again.
            self._socket.close()
            self._socket = self._connect()
            raise TimeoutError(f"no answer from {self.address}") from e
        if isinstance(answer, dict) and "error" in answer:
            raise ServerError(answer["error"])
        return answer

    def modality(self) -> dict[str, dict[str, Any]]:
        """What the model wants and gives: per modality its keys and delta indices."""
        return self.call("get_modality_config")

    def action(self, observation: dict[str, Any]) -> dict[str, np.ndarray]:
        """The predicted steps of every part of the action, (horizon, width), absolute."""
        parts, _ = self.call("get_action", observation=observation, options=None)
        return {key: np.asarray(value[0], dtype=np.float64) for key, value in parts.items()}

    def reset(self) -> None:
        self.call("reset", options=None)

    def close(self) -> None:
        self._socket.close()
        self._context.term()


def observation(
    images: dict[str, np.ndarray], state: dict[str, np.ndarray], task: str
) -> dict[str, Any]:
    """One moment as GR00T wants it. ``images``: RGB (T, h, w, 3). ``state``: (width,)."""
    return {
        "video": {name: frames[None] for name, frames in images.items()},
        "state": {k: np.asarray(v, dtype=np.float32)[None, None] for k, v in state.items()},
        "language": {"annotation.human.task_description": [[task]]},
    }
