"""Mocked function-calling APIs, defined per task (DeepSeek-V4.1-style "mocked tools").

Task spec::

    "mock_api": {
      "state": {"logged_in": false},
      "tools": [
        {"name": "get_order", "description": "...", "parameters": {JSON schema},
         "responses": [
           {"match": {"order_id": "A17"}, "response": {"status": "shipped"}},
           {"match": {"order_id": "A17"}, "when_state": {"logged_in": true},
            "set_state": {"viewed": true}, "response": {...}},
           {"match": {}, "response": {"error": "order not found"}}
         ]}
      ]
    }

Rules are tried in order; a rule applies when every ``match`` key equals the argument
(strings compared case/whitespace-insensitively, numbers numerically) and every
``when_state`` key equals the episode state. ``set_state`` updates the per-episode state
(stateful flows: search -> book -> confirm). No rule -> ``{"error": "no matching record"}``.
Responses are deterministic, so rewards can check the call log and final state exactly.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Mapping

from . import Tool, ToolContext


def _norm(value: Any) -> Any:
    if isinstance(value, str):
        stripped = " ".join(value.split()).casefold()
        try:
            return float(stripped) if stripped.replace(".", "", 1).lstrip("-").isdigit() else stripped
        except ValueError:
            return stripped
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        return [_norm(v) for v in value]
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in value.items()}
    return value


def args_match(pattern: Mapping[str, Any], args: Mapping[str, Any]) -> bool:
    return all(k in args and _norm(args[k]) == _norm(v) for k, v in pattern.items())


class MockState:
    def __init__(self, spec: Mapping[str, Any] | None):
        self.state: dict = copy.deepcopy(dict((spec or {}).get("state", {})))


def _make_fn(tool_spec: Mapping[str, Any]):
    rules = list(tool_spec.get("responses", []))

    def fn(ctx: ToolContext, args: dict) -> str:
        if ctx.mock_api is None:
            ctx.mock_api = MockState({})
        state = ctx.mock_api.state
        for rule in rules:
            if not args_match(rule.get("match", {}), args):
                continue
            if any(state.get(k) != v for k, v in rule.get("when_state", {}).items()):
                continue
            state.update(copy.deepcopy(rule.get("set_state", {})))
            resp = rule.get("response", {})
            return resp if isinstance(resp, str) else json.dumps(resp, ensure_ascii=False)
        return json.dumps({"error": "no matching record"})

    return fn


def mock_tools(spec: Mapping[str, Any]) -> list[Tool]:
    tools = []
    for t in spec.get("tools", []):
        params = t.get("parameters") or {"type": "object", "properties": {}}
        tools.append(Tool(t["name"], t.get("description", ""), params, _make_fn(t)))
    return tools
