"""What GR00T sees and predicts for this robot. Runs in GR00T's environment, not in ours.

Pass it as --modality-config-path. It is registered as NEW_EMBODIMENT, and a checkpoint keeps
it, so a server started from the checkpoint does not need this file.

    G7_CAMERAS=left_wrist,right_wrist   other cameras than all three
    G7_ACTIONS=joint                    joint angles instead of hand poses
    G7_HORIZON=40                       steps predicted at once (at most 40)
    G7_TORQUE=1                         also look at the motors' torque feedback

The names are those of g7_openarm_policy/layout.py.
"""

import os

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

CAMERAS = os.environ.get("G7_CAMERAS", "head,left_wrist,right_wrist").split(",")
ACTIONS = os.environ.get("G7_ACTIONS", "hand")
HORIZON = int(os.environ.get("G7_HORIZON", "40"))
TORQUE = os.environ.get("G7_TORQUE", "0") == "1"
if ACTIONS not in ("hand", "joint"):
    raise ValueError(f"G7_ACTIONS must be hand or joint, not {ACTIONS!r}")

HANDS = ["left_eef", "right_eef"]
GRIPPERS = ["left_gripper", "right_gripper"]
ARMS = ["left_arm", "right_arm"]
TORQUES = ["left_torque", "right_torque"] if TORQUE else []

# Relative to the measured state, as the base model was trained: the same motion looks the
# same wherever the hand is. The server turns it back into absolute poses.
moves = HANDS if ACTIONS == "hand" else ARMS
relative = [
    ActionConfig(
        rep=ActionRepresentation.RELATIVE,
        type=ActionType.EEF if ACTIONS == "hand" else ActionType.NON_EEF,
        format=ActionFormat.XYZ_ROT6D if ACTIONS == "hand" else ActionFormat.DEFAULT,
        state_key=key,
    )
    for key in moves
]
absolute = [
    ActionConfig(
        rep=ActionRepresentation.ABSOLUTE,
        type=ActionType.NON_EEF,
        format=ActionFormat.DEFAULT,
        state_key=key,
    )
    for key in GRIPPERS
]

register_modality_config(
    {
        "video": ModalityConfig(delta_indices=[0], modality_keys=CAMERAS),
        "state": ModalityConfig(
            delta_indices=[0], modality_keys=[*HANDS, *GRIPPERS, *ARMS, *TORQUES]
        ),
        "action": ModalityConfig(
            delta_indices=list(range(HORIZON)),
            modality_keys=[*moves, *GRIPPERS],
            action_configs=[*relative, *absolute],
        ),
        "language": ModalityConfig(
            delta_indices=[0], modality_keys=["annotation.human.task_description"]
        ),
    },
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
)
