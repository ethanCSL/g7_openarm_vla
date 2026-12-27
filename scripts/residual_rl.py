"""Learn a small correction on top of a frozen policy, and run it on the robot.
See `--help` and modules/g7_openarm_residual_rl/README.md.

    uv run scripts/residual_rl.py evaluate residual_rl/peg.toml correction=models/peg.pt
"""

from g7_openarm_residual_rl.cli import main

if __name__ == "__main__":
    main()
