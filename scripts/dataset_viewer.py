"""Look through the console's recordings and the LeRobot datasets made from them, in a browser.
See `--help` and modules/g7_openarm_policy/src/g7_openarm_policy/viewer/README.md.

    uv run scripts/dataset_viewer.py --open
"""

from g7_openarm_policy.viewer.cli import main

if __name__ == "__main__":
    main()
