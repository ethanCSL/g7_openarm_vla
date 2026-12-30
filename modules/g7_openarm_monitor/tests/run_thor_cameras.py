"""The camera program of another computer, with test pictures and a clock that is wrong.

``python run_thor_cameras.py folder seconds_ahead``. Prints its port.
"""

import sys
import time
from pathlib import Path

folder, ahead, real = Path(sys.argv[1]), float(sys.argv[2]), time.time
time.time = lambda: real() + ahead

from g7_openarm_monitor.task import cameras, remote_cameras  # noqa: E402

remote_cameras.LEASE_S = 2.0


def make(clock, finished):
    films = cameras.fakes((320, 240), 30, clock)
    return cameras.Cameras(films, folder / "video", folder / "shown", finished=finished)


service = remote_cameras.Service(make, folder / "video", "127.0.0.1", 0, folder / "shown")
print(service.port, flush=True)
service.run()
