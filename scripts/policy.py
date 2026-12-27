"""Demonstrations to a LeRobot dataset, and a policy server against held-out demonstrations.
See `--help` and modules/g7_openarm_policy/README.md.

    uv run scripts/policy.py convert --out datasets/nut
"""

from g7_openarm_policy.cli import main

if __name__ == "__main__":
    main()
