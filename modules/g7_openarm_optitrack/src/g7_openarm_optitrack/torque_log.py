"""Joint angle, velocity and torque of both arms, recorded from DDS during joint sweeps.

One CSV row per rt/lowstate message (hardware.hz, 100 Hz):

    t                  seconds since the first row (this computer's clock)
    tick, status       LowState_.tick and the hardware status bits (hardware_link.py)
    <J>_q, <J>_dq      joint angle [rad] and velocity [rad/s], J = L1..L7, R1..R7
    <J>_tau            the motor's torque feedback [Nm] (tau_est)
    <J>_tau_cmd        the torque the last rt/lowcmd asks for at this state:
                       kp (q_cmd - q) + kd (dq_cmd - dq) + tau  [Nm]
    grip_left/right    gripper openness (moves the fingers' mass)
    quat_w..quat_z     base orientation from rt/odom (gravity in base_link)

Angles and torques are in the controllers' convention (after the hardware's
<arm>_arm_direction and offsets), the convention of the URDF.
"""

from __future__ import annotations

import contextlib
import csv
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Callable

FloatArray = npt.NDArray[np.float64]

LOG_DIR = Path("logs") / "joint_sweep"
JOINT_NAMES = tuple(f"{side}{j}" for side in "LR" for j in range(1, 8))  # ARM_JOINT order
FIELDS = ("q", "dq", "tau", "tau_cmd")
COLUMNS = (
    "t",
    "tick",
    "status",
    *(f"{name}_{field}" for field in FIELDS for name in JOINT_NAMES),
    "grip_left",
    "grip_right",
    "quat_w",
    "quat_x",
    "quat_y",
    "quat_z",
)
FLUSH_S = 0.5


def new_path(kind: str = "sweep") -> Path:
    """logs/joint_sweep/<time>-<kind>.csv"""
    return LOG_DIR / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}-{kind}.csv"


def latest(kind: str = "sweep") -> Path:
    paths = sorted(LOG_DIR.glob(f"*-{kind}.csv"), key=lambda p: p.stat().st_mtime)
    if not paths:
        raise SystemExit(f"no recordings matching {LOG_DIR / f'*-{kind}.csv'}")
    return paths[-1]


@dataclass
class TorqueRecording:
    t: FloatArray  # (N,) [s]
    tick: npt.NDArray[np.int64]  # (N,)
    status: npt.NDArray[np.int64]  # (N,)
    q: FloatArray  # (N, 14) [rad], ARM_JOINT order
    dq: FloatArray  # (N, 14) [rad/s]
    tau: FloatArray  # (N, 14) [Nm] motor feedback
    tau_cmd: FloatArray  # (N, 14) [Nm] commanded (nan before the first rt/lowcmd)
    grip: FloatArray  # (N, 2) openness, left and right
    quat: FloatArray  # (N, 4) w, x, y, z

    def __len__(self) -> int:
        return len(self.t)

    def take(self, index: npt.ArrayLike) -> TorqueRecording:
        return TorqueRecording(
            **{name: getattr(self, name)[index] for name in self.__dataclass_fields__}
        )


def load(path: str | Path) -> TorqueRecording:
    with Path(path).open(newline="") as file:
        reader = csv.reader(file)
        header = next(reader, None)
        if header is None or tuple(header) != COLUMNS:
            raise ValueError(f"{path}: not a joint sweep torque recording")
        rows = [r for r in reader if len(r) == len(COLUMNS)]
    data = np.array(rows, dtype=np.float64).reshape(-1, len(COLUMNS))
    col = {name: i for i, name in enumerate(COLUMNS)}

    def block(field: str) -> FloatArray:
        return data[:, [col[f"{name}_{field}"] for name in JOINT_NAMES]]

    return TorqueRecording(
        t=data[:, col["t"]],
        tick=data[:, col["tick"]].astype(np.int64),
        status=data[:, col["status"]].astype(np.int64),
        q=block("q"),
        dq=block("dq"),
        tau=block("tau"),
        tau_cmd=block("tau_cmd"),
        grip=data[:, [col["grip_left"], col["grip_right"]]],
        quat=data[:, [col["quat_w"], col["quat_x"], col["quat_y"], col["quat_z"]]],
    )


def write(path: str | Path, rec: TorqueRecording) -> None:
    """Write a recording (tests, edited recordings) in the format ``load`` reads."""
    with Path(path).open("w", newline="") as file:
        out = csv.writer(file)
        out.writerow(COLUMNS)
        for k in range(len(rec)):
            out.writerow(
                [f"{rec.t[k]:.4f}", int(rec.tick[k]), int(rec.status[k])]
                + [f"{v:.6f}" for v in rec.q[k]]
                + [f"{v:.5f}" for v in rec.dq[k]]
                + [f"{v:.4f}" for v in rec.tau[k]]
                + [f"{v:.4f}" for v in rec.tau_cmd[k]]
                + [f"{v:.4f}" for v in rec.grip[k]]
                + [f"{v:.6f}" for v in rec.quat[k]]
            )


class TorqueRecorder:
    """Writes every rt/lowstate (with the latest rt/lowcmd and rt/odom) to a CSV.

    Joins the robot's DDS domain from config.toml [dds] (G7_DDS_INTERFACE,
    G7_DDS_PEERS); start it after the controllers so a hardware interface in
    this process has started rt/lowstate.
    """

    def __init__(self, path: str | Path, log: Callable[[str], None] = print) -> None:
        from unitree_sdk2py.idl.default import HGLowCmd_, HGLowState_

        from g7_openarm_config import dds_config
        from g7_openarm_config.config import Topics
        from g7_openarm_idl import Odom
        from g7_openarm_utils import ChannelFactoryInitialize, build_sub
        from g7_openarm_utils.hardware_link import STATUS_SLOT
        from g7_openarm_utils.layout import ARM_JOINT, Joint, low_idx

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._log = log
        self._idx = [low_idx(j) for j in ARM_JOINT]
        self._grip = (low_idx(Joint.L8), low_idx(Joint.R8))
        self._status_slot = STATUS_SLOT
        self._lock = threading.Lock()
        self._pending: list[list[str]] = []
        self._cmd = None
        self._quat = (np.nan, np.nan, np.nan, np.nan)
        self._t0: float | None = None
        self.rows = 0
        self.last_t: float | None = None
        self._file = self.path.open("w", newline="")
        self._csv = csv.writer(self._file)
        self._csv.writerow(COLUMNS)
        self._stop = threading.Event()
        self._writer = threading.Thread(target=self._flush_loop, daemon=True)
        self._writer.start()
        ChannelFactoryInitialize(dds_config.domain_id, dds_config.interface)
        self._subs = [
            build_sub(Topics.lowcmd, HGLowCmd_, self._on_lowcmd),
            build_sub(Topics.odom, Odom, self._on_odom),
            build_sub(Topics.lowstate, HGLowState_, self._on_lowstate),
        ]

    def _on_lowcmd(self, msg) -> None:
        self._cmd = msg

    def _on_odom(self, msg) -> None:
        q = msg.quaternion
        self._quat = (q.w, q.x, q.y, q.z)

    def _on_lowstate(self, msg) -> None:
        now = time.monotonic()
        if self._t0 is None:
            self._t0 = now
        motors = [msg.motor_state[i] for i in self._idx]
        q = [m.q for m in motors]
        dq = [m.dq for m in motors]
        cmd = self._cmd
        if cmd is None:
            tau_cmd = ["nan"] * len(motors)
        else:
            tau_cmd = []
            for i, qi, dqi in zip(self._idx, q, dq, strict=True):
                c = cmd.motor_cmd[i]
                tau_cmd.append(f"{c.kp * (c.q - qi) + c.kd * (c.dq - dqi) + c.tau:.4f}")
        row = (
            [f"{now - self._t0:.4f}", str(int(msg.tick)), str(int(msg.reserve[self._status_slot]))]
            + [f"{v:.6f}" for v in q]
            + [f"{v:.5f}" for v in dq]
            + [f"{m.tau_est:.4f}" for m in motors]
            + tau_cmd
            + [f"{msg.motor_state[i].q:.4f}" for i in self._grip]
            + [f"{v:.6f}" for v in self._quat]
        )
        with self._lock:
            self._pending.append(row)
        self.last_t = now

    def _flush(self) -> None:
        with self._lock:
            rows, self._pending = self._pending, []
        if rows:
            self._csv.writerows(rows)
            self._file.flush()
            self.rows += len(rows)

    def _flush_loop(self) -> None:
        while not self._stop.wait(FLUSH_S):
            self._flush()

    def age(self) -> float | None:
        """Seconds since the last rt/lowstate, None before the first."""
        return None if self.last_t is None else time.monotonic() - self.last_t

    def status_line(self) -> str:
        age = self.age()
        odom = "odom ok" if np.isfinite(self._quat[0]) else "no odom"
        cmd = "lowcmd ok" if self._cmd is not None else "no lowcmd"
        state = "no lowstate" if age is None else f"lowstate {age:.2f} s old"
        return f"{state}, {cmd}, {odom}, {self.rows} rows"

    def stop(self) -> None:
        for sub in self._subs:
            with contextlib.suppress(Exception):  # closing a reader at shutdown
                sub.Close()
        self._stop.set()
        self._writer.join(timeout=2.0)
        self._flush()
        self._file.close()
