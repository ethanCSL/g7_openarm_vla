from __future__ import annotations

from cyclonedds.idl import IdlStruct
from cyclonedds.internal import SampleInfo

class MocapPose(IdlStruct):
    tracking_valid: bool
    x: float
    y: float
    z: float
    qw: float
    qx: float
    qy: float
    qz: float

    def __init__(
        self,
        tracking_valid: bool,
        x: float,
        y: float,
        z: float,
        qw: float,
        qx: float,
        qy: float,
        qz: float,
    ) -> None: ...

class Mocap(IdlStruct):
    frame_number: int
    timestamp: float
    base_link: MocapPose
    left_target: MocapPose
    right_target: MocapPose

    sample_info: SampleInfo

    def __init__(
        self,
        frame_number: int,
        timestamp: float,
        base_link: MocapPose,
        left_target: MocapPose,
        right_target: MocapPose,
    ) -> None: ...

def MocapPose_default() -> MocapPose: ...
def Mocap_default() -> Mocap: ...
