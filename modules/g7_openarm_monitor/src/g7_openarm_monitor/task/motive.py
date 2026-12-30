"""Which rigid bodies Motive has, asked of Motive itself.

Three small NatNet messages, sent once when somebody wants the list. Motive answers whoever
asks beside the driver, which keeps its own connection; nothing in Motive changes.
"""

# ruff: noqa: RUF001 (the page is in Chinese)
from __future__ import annotations

import contextlib
import socket
import struct
import time

CONNECT, SERVER_INFO, REQUEST_MODEL, MODEL = 0, 1, 4, 5
MARKER_SET, RIGID_BODY, LAST_KIND = 0, 1, 9  # up to assets (5); some more may come
SIZED = (4, 1)
AGAIN_S = 0.5  # a datagram can get lost
_HEAD = struct.Struct("<HH")  # message, bytes behind this
_INT = struct.Struct("<i")


class MotiveError(RuntimeError):
    """Why Motive's list could not be read, in the page's language."""


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data, self.at = data, 0

    def number(self) -> int:
        (value,) = _INT.unpack_from(self.data, self.at)
        self.at += _INT.size
        return value

    def text(self) -> str:
        end = self.data.index(b"\0", self.at)
        value = self.data[self.at : end].decode("utf-8", "replace")
        self.at = end + 1
        return value

    def skip(self, size: int) -> None:
        if size < 0 or self.at + size > len(self.data):
            raise ValueError("cut off")
        self.at += size


def rigid_bodies(model: bytes, version: tuple[int, int]) -> list[str]:
    """The names in a NAT_MODELDEF message of a Motive that speaks this version of NatNet. Since
    4.1 every part tells its size, but not to somebody who has not said that they know of it:
    Motive 3.5 (NatNet 4.5) answers ``ask`` as 4.0 did."""
    if version >= SIZED:
        with contextlib.suppress(ValueError, struct.error):
            return _names(model, version)
        version = (4, 0)
    return _names(model, version)


def _names(model: bytes, version: tuple[int, int]) -> list[str]:
    """Motive lists marker sets and rigid bodies before everything else."""
    names = []
    data = _Reader(model)
    for _ in range(data.number()):
        kind = data.number()
        if not 0 <= kind <= LAST_KIND:
            raise ValueError(f"no part is of kind {kind}")
        end = None
        if version >= SIZED:
            size = data.number()
            end = data.at + size
        if kind == RIGID_BODY:
            names.append(data.text())
            if end is None:
                _rest_of_a_body(data, version)
        elif end is None and kind == MARKER_SET:
            data.text()
            for _ in range(data.number()):
                data.text()
        elif end is None:
            break
        if end is not None:
            data.skip(end - data.at)
    return names


def _rest_of_a_body(data: _Reader, version: tuple[int, int]) -> None:
    data.skip(4 + 4 + 12)  # number, parent, offset
    if version < (3, 0):
        return
    markers = data.number()
    data.skip(markers * (12 + 4))  # places, labels
    if version >= (4, 0):
        for _ in range(markers):
            data.text()


def ask(server: str, port: int = 1510, local: str = "", seconds: float = 2.0) -> list[str]:
    """The names of Motive's rigid bodies. ``local``: this computer's address on its network."""
    # Zeros behind the name, where newer clients write the version of NatNet that they know.
    hello = _HEAD.pack(CONNECT, 270) + b"Ping".ljust(270, b"\0")
    question = _HEAD.pack(REQUEST_MODEL, 0)
    version: tuple[int, int] | None = None
    until = time.monotonic() + seconds
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as line:
        try:
            line.bind((local, 0))
        except OSError as e:
            raise MotiveError(f"設定檔的 local_address {local} 不是這台電腦的位址") from e
        asked = 0.0
        while (now := time.monotonic()) < until:
            if now - asked >= AGAIN_S:
                asked = now
                with contextlib.suppress(OSError):  # no way there now: the end says so
                    line.sendto(question if version else hello, (server, port))
            line.settimeout(max(min(asked + AGAIN_S, until) - time.monotonic(), 0.01))
            try:
                answer, sender = line.recvfrom(1 << 16)
            except OSError:
                continue  # nothing yet, or nobody at that port
            if sender[0] != server or len(answer) < _HEAD.size:
                continue
            kind, body = _HEAD.unpack_from(answer)[0], answer[_HEAD.size :]
            if kind == SERVER_INFO and version is None and len(body) >= 264:
                version, asked = (body[260], body[261]), 0.0
            elif kind == MODEL and version:
                try:
                    return rigid_bodies(body, version)
                except (ValueError, struct.error) as e:
                    raise MotiveError(
                        f"看不懂 Motive 的名單（NatNet {version[0]}.{version[1]}）"
                    ) from e
    raise MotiveError(f"Motive（{server}）沒有回應")
