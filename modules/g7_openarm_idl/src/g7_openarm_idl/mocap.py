from dataclasses import dataclass

import cyclonedds.idl.annotations as annotate
import cyclonedds.idl.types as types
from cyclonedds.idl import IdlStruct


@dataclass
@annotate.final
@annotate.autoid("sequential")
class MocapPose(IdlStruct, typename="MocapPose"):
    """One rigid body pose in Motive's world frame (meters)."""

    tracking_valid: bool
    x: types.float64
    y: types.float64
    z: types.float64
    qw: types.float64
    qx: types.float64
    qy: types.float64
    qz: types.float64


@dataclass
@annotate.final
@annotate.autoid("sequential")
class Mocap(IdlStruct, typename="Mocap"):
    frame_number: types.int32
    timestamp: types.float64  # Motive time [s]
    base_link: MocapPose
    left_target: MocapPose
    right_target: MocapPose


def MocapPose_default():
    return MocapPose(False, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)  # type: ignore


def Mocap_default():
    return Mocap(0, 0.0, MocapPose_default(), MocapPose_default(), MocapPose_default())  # type: ignore
