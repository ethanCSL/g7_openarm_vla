"""Python runs this at its start wherever PYTHONPATH holds this folder.

With G7_REHEARSAL_BLIND set, MuJoCo's window is not opened: without a graphics card, drawing it
takes a whole processor from programs that have to answer within 50 ms.
"""

import os
import sys


class _NoWindow:
    """Finds a module for `mujoco.viewer` that shows nothing."""

    @staticmethod
    def find_spec(name, path=None, target=None):
        if name != "mujoco.viewer":
            return None
        from importlib.machinery import ModuleSpec

        return ModuleSpec(name, _NoWindow)

    @staticmethod
    def create_module(spec):
        return None

    @staticmethod
    def exec_module(module):
        from threading import RLock

        class Handle:
            def __init__(self):
                self._lock = RLock()

            def lock(self):
                return self._lock

            def sync(self, state_only=False):
                pass

            def is_running(self):
                return True

            def close(self):
                pass

        module.launch_passive = lambda *args, **kwargs: Handle()


if os.environ.get("G7_REHEARSAL_BLIND"):
    sys.meta_path.insert(0, _NoWindow)
