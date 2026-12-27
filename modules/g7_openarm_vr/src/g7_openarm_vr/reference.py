"""Which robot pose belongs to which controller pose, and when that is decided anew.

Upstream decides it once, when the VR source is selected: the controllers as they are then
belong to the hands hanging down with every joint at zero. After `home` the hands are in front
of the robot instead, so `wbc start` made both of them swing half a metre down and back within
a second. Here the pose is taken from the robot, until the WBC sends its first command: the
hands stay where they are when tracking starts, wherever the person holds the controllers.
The same goes for a Quest that was silent for a moment (the headset taken off, the network):
the hands go on from where they stopped and do not jump to where the controllers are by then.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from .pose_mapping import RelativePoseMapper

SILENT_S = 0.3  # the Quest sends about 72 packets a second
Pose = npt.NDArray[np.float64]
Poses = tuple[Pose, Pose]  # left, right


class HandReference:
    def __init__(
        self,
        controllers: Poses,
        origin: Poses,
        hands: Callable[[], Poses | None],
        say: Callable[[str], None] = print,
    ) -> None:
        """``hands``: both TCP poses the robot measures now, None while it does not tell."""
        self._hands, self._say = hands, say
        self.silent = False
        self._rebase(controllers, origin)

    def _rebase(self, controllers: Poses, robot: Poses) -> None:
        self._mappers = tuple(
            RelativePoseMapper.from_poses(c, r) for c, r in zip(controllers, robot, strict=True)
        )
        self.targets: Poses = robot

    def step(self, controllers: Poses, age: float, tracking: bool) -> Poses:
        """The targets now. ``age``: of the newest packet [s]. ``tracking``: the WBC follows."""
        if age > SILENT_S:
            if not self.silent:
                self.silent = True
                self._say(f"Quest silent for {age:.1f} s: the hands stay where they are")
        elif self.silent:
            self.silent = False
            self._say("Quest back: the hands go on from where they are")
            self._rebase(controllers, self.targets)
        if not tracking and (hands := self._hands()) is not None:
            self._rebase(controllers, hands)
        elif not self.silent:
            left, right = (m.map(c) for m, c in zip(self._mappers, controllers, strict=True))
            self.targets = (left, right)
        return self.targets
