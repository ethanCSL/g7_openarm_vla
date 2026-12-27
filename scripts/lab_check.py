"""Is everything ready for today? See g7_openarm_monitor/arrival.py.

uv run scripts/lab_check.py [thor | live | bodies --add]
"""

import sys

from g7_openarm_monitor.arrival import main

if __name__ == "__main__":
    sys.exit(main())
