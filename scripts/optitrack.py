"""OptiTrack vs forward kinematics of the arm TCPs. See `--help` and
modules/g7_openarm_optitrack/README.md.

    uv run scripts/optitrack.py static
    uv run scripts/optitrack.py dynamic
    uv run scripts/optitrack.py plot
"""

from g7_openarm_optitrack.cli import main

if __name__ == "__main__":
    main()
