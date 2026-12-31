"""The place for the Python files of OptiTrack's NatNet SDK, which this repository does not have:
see the README of this module."""

import sys
from pathlib import Path

# As OptiTrack ships them, the files import each other by their bare names.
if (_HERE := str(Path(__file__).parent)) not in sys.path:
    sys.path.append(_HERE)
