"""Replay recordings in simulation and find friction, stiffness and the like.
See `--help` and modules/g7_openarm_real2sim/README.md.

    uv run scripts/real2sim.py identify trials/ --sim mujoco
"""

from g7_openarm_real2sim.cli import main

if __name__ == "__main__":
    main()
