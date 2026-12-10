import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
_TOK_CANDIDATES = [
    os.environ.get("OELLM_TOKENIZER"),
    os.path.expanduser("~/.cache/oellm/tokenizers/tokenizer-256k-agent"),
    "/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent",
]
TOKENIZER = next((p for p in _TOK_CANDIDATES if p and os.path.exists(os.path.join(p, "tokenizer.json"))), None)


class MockChatClient:
    """Stands in for OpenAIClient: ``policy(messages, n, sampling, tools) -> list of dict choices``
    ({content, reasoning, tool_calls, finish_reason}); records every call."""

    def __init__(self, policy, name="mock"):
        self.policy = policy
        self.calls = []
        self.name = name

    async def chat(self, messages, n=1, sampling=None, tools=None, extra_body=None):
        from oellm_autoexp.traces.client import ChatResult, Choice

        self.calls.append({"messages": messages, "n": n, "sampling": sampling, "tools": tools,
                           "extra_body": extra_body})
        outs = self.policy(messages, n, sampling, tools)
        choices = [Choice(content=o.get("content", ""), reasoning=o.get("reasoning"),
                          tool_calls=o.get("tool_calls") or [], finish_reason=o.get("finish_reason", "stop"))
                   for o in outs]
        return ChatResult(choices, {"prompt_tokens": 10, "completion_tokens": 20 * n}, 0.01, self.name)

    async def aclose(self):
        pass


@pytest.fixture
def mock_client_cls():
    return MockChatClient


@pytest.fixture
def tokenizer_path():
    if TOKENIZER is None:
        pytest.skip("tokenizer-256k-agent not available")
    return TOKENIZER


@pytest.fixture(autouse=True)
def _ws_root(tmp_path, monkeypatch):
    monkeypatch.setenv("OELLM_RL_WORKSPACE_ROOT", str(tmp_path / "ws"))
    sys.path.insert(0, str(ROOT))
    yield
