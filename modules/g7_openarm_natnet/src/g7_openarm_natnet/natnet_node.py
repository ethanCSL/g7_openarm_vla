"""Stream NatNet (OptiTrack Motive) rigid bodies to rt/mocap.

Startup: connect to Motive, wait for NAT_SERVERINFO, then request NAT_MODELDEF
and map the Motive rigid bodies named in [natnet] to their streaming ids.
The mapping stays inside this node; only once every name is mapped does
rt/mocap start publishing (one named Mocap per mocap frame). If Motive answers
but a configured name is missing (at startup or after a remap), the node raises
RuntimeError.
"""

from __future__ import annotations

import contextlib
import socket
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from g7_openarm_config.config import Topics
from g7_openarm_idl import Mocap, MocapPose, MocapPose_default
from g7_openarm_utils import ChannelFactoryInitialize, build_pub

from .config import config

try:
    from .sdk.NatNetClient import NatNetClient
except ModuleNotFoundError as e:
    raise SystemExit(
        f"OptiTrack's NatNet SDK is not on this computer ({e}).\n"
        f"Put its Python files into {Path(__file__).parent / 'sdk'}\n"
        "as modules/g7_openarm_natnet/README.md says."
    ) from e

if TYPE_CHECKING:
    from .sdk import DataDescriptions

RETRY_INTERVAL = 1.0  # s


def _decode_name(name: bytes | str) -> str:
    return name.decode("utf-8") if isinstance(name, bytes) else name


class NatNetNode:
    def __init__(self) -> None:
        self.names = config.rigid_bodies
        self.publisher = build_pub(Topics.mocap, Mocap)

        self._lock = threading.Lock()
        self._modeldef: dict[str, int] | None = None  # every rigid body: name -> id
        self._ids: list[int] | None = None  # streaming id for each configured name
        self._last: list[MocapPose] = [MocapPose_default() for _ in self.names]
        self._modeldef_event = threading.Event()
        # Set by the SDK socket thread; raised from the main thread.
        self._error: RuntimeError | None = None
        self._last_remap = 0.0

        self.client = NatNetClient()
        self.client.print_level = 0
        self.client.set_server_address(config.server_ip)
        self.client.set_client_address(config.local_ip)
        self.client.set_use_multicast(False)  # unicast only
        self.client.data_descriptions_listener = self._on_data_descriptions
        self.client.new_frame_with_data_listener = self._on_frame

    def _send(self, command: int) -> None:
        self.client.send_request(
            self.client.command_socket,
            command,
            "",
            (config.server_ip, self.client.command_port),
        )

    def start(self) -> None:
        print(
            f"NatNet: server {config.server_ip}:{self.client.command_port}, "
            f"local {config.local_ip}"
        )
        if not self.client.run():
            raise RuntimeError("NatNet: could not open sockets")

        # run() already sent one NAT_CONNECT; repeat it until Motive answers.
        deadline = time.monotonic() + RETRY_INTERVAL
        while not self.client.connected():
            if time.monotonic() >= deadline:
                print("NatNet: waiting for Motive (NAT_SERVERINFO)...")
                self._send(self.client.NAT_CONNECT)
                deadline = time.monotonic() + RETRY_INTERVAL
            time.sleep(0.05)
        print(
            f"NatNet: connected to {self.client.get_application_name()} "
            f"{'.'.join(map(str, self.client.get_server_version()))}, NatNet "
            f"{'.'.join(map(str, self.client.get_nat_net_requested_version()))}"
        )

        self._resolve_rigid_bodies()
        print("NatNet: publishing rt/mocap")

    def _resolve_rigid_bodies(self) -> None:
        self._send(self.client.NAT_REQUEST_MODELDEF)
        while not self._modeldef_event.wait(RETRY_INTERVAL):
            print("NatNet: waiting for NAT_MODELDEF...")
            self._send(self.client.NAT_REQUEST_MODELDEF)
        self.check()

    def check(self) -> None:
        """Raise the mapping error recorded by the socket thread, if any."""
        with self._lock:
            error = self._error
        if error is not None:
            raise error

    def _on_data_descriptions(self, descs: DataDescriptions.DataDescriptions) -> None:
        modeldef = {_decode_name(rb.sz_name): int(rb.id_num) for rb in descs.rigid_body_list}
        missing = [name for name in self.names if name not in modeldef]
        ids = None if missing else [modeldef[name] for name in self.names]
        error = None
        if missing:
            error = RuntimeError(
                f"NatNet: rigid bodies {missing} not in Motive NAT_MODELDEF "
                f"(available: {sorted(modeldef)}); check [natnet] in config.toml"
            )

        with self._lock:
            changed = modeldef != self._modeldef
            self._modeldef = modeldef
            self._ids = ids
            if error is not None and self._error is None:
                self._error = error
        if changed:
            print("NatNet: NAT_MODELDEF rigid bodies (name -> id):")
            for name, rb_id in sorted(modeldef.items(), key=lambda item: item[1]):
                used = "  (used)" if name in self.names else ""
                print(f"  {rb_id:4d}  {name}{used}")
        self._modeldef_event.set()

    def _on_frame(self, data: dict[str, Any]) -> None:
        now = time.monotonic()
        if data["tracked_models_changed"] and now - self._last_remap > RETRY_INTERVAL:
            # Rigid bodies were added/removed/renamed in Motive: remap.
            self._last_remap = now
            self._send(self.client.NAT_REQUEST_MODELDEF)

        with self._lock:
            ids = self._ids
        if ids is None:
            return

        by_id = {rb.id_num: rb for rb in data["mocap_data"].rigid_body_data.rigid_body_list}
        poses: list[MocapPose] = []
        for slot, rb_id in enumerate(ids):
            rb = by_id.get(rb_id)
            if rb is None:
                # Not in this frame: keep the last pose, flagged as lost.
                last = self._last[slot]
                pose = MocapPose(False, last.x, last.y, last.z, last.qw, last.qx, last.qy, last.qz)
            else:
                x, y, z = rb.pos
                qx, qy, qz, qw = rb.rot  # NatNet order
                pose = MocapPose(bool(rb.tracking_valid), x, y, z, qw, qx, qy, qz)
            poses.append(pose)
        self._last = poses

        base_link, left_target, right_target = poses
        self.publisher.Write(
            Mocap(
                int(data["frame_number"]),
                float(data["timestamp"]),
                base_link,
                left_target,
                right_target,
            )
        )

    def shutdown(self) -> None:
        if self.client.command_socket is None:
            return
        self.client.stop_threads = True
        # close() alone does not wake a thread blocked in recvfrom() on Linux,
        # and the SDK's shutdown() joins those threads.
        for sock in (self.client.command_socket, self.client.data_socket):
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        self.client.shutdown()


def main() -> None:
    ChannelFactoryInitialize(config.dds.domain_id, config.dds.interface)
    node = NatNetNode()
    try:
        node.start()
        while True:
            time.sleep(0.2)
            node.check()
    finally:
        node.shutdown()


if __name__ == "__main__":
    main()
