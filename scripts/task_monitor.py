"""The two-arm operator console in a browser: OptiTrack, the robot, cameras and recording,
for any task. See `--help` and modules/g7_openarm_monitor/README.md.

    uv run scripts/task_monitor.py demo --open
"""

from g7_openarm_monitor.task.cli import main

if __name__ == "__main__":
    main()
