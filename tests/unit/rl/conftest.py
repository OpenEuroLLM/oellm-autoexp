import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
MEGATRON = ROOT / "submodules" / "Megatron-LM"
if MEGATRON.exists() and str(MEGATRON) not in sys.path:
    sys.path.insert(0, str(MEGATRON))


@pytest.fixture
def workspace(tmp_path):
    from oellm_autoexp.rl.sandbox import Workspace

    ws = Workspace.create(tmp_path / "ws_root")
    yield ws
    ws.cleanup()
