import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
FOLDERS = [ROOT, Path("~/g7_openarm_isaac")]


@pytest.fixture(scope="session")
def setup_of():
    """A setup of residual_rl/ whose robot model can be found, coarse and quick; else a skip."""
    pytest.importorskip("mujoco")
    from dataclasses import replace

    from g7_openarm_residual_rl import settings

    def load(name: str, **changes):
        setup = settings.load(ROOT / "residual_rl" / f"{name}.toml", **changes)
        try:
            settings.find(setup.shape.model, FOLDERS)
        except FileNotFoundError as error:
            pytest.skip(str(error))
        return replace(setup, shape=replace(setup.shape, dt=0.002))

    return load


@pytest.fixture
def folders():
    return FOLDERS


@pytest.fixture
def read():
    return lambda path: json.loads(Path(path).read_text(encoding="utf-8"))
