"""``rubric_judge`` RL verifier: weighted fraction of rubric items a remote judge marks as met.

Task spec (written by the env / prompt pool; the rubric is generated offline by ``rubric.generate_rubric``)::

    {"type": "rubric_judge",
     "prompt": "<the user prompt as the policy saw it>",
     "rubric": [{"item": "...", "weight": 5, "kind": "must"}, ...],
     "judge": {"url": "http://judge:8000/v1",          # default: $OELLM_JUDGE_URL
               "model": "...",                         # default: $OELLM_JUDGE_MODEL / the first served model
               "template": "rubric_item",              # or rubric_batch (one call per response)
               "chat_template_kwargs": {"enable_thinking": false},
               "cache": "/path/judge_cache.jsonl",     # optional; default $OELLM_JUDGE_CACHE
               "retries": 5, "timeout_s": 300, "concurrency": 16}}

Only the visible answer is judged (the dispatcher passes the text after ``</think>``, and truncated /
unclosed-think responses score 0 before the call). The judge samples deterministically (template sampling,
temperature 0 + seed), so equal responses get equal rewards; repeated responses hit the cache.
If every judge call fails the reward is 0 with ``infra_error`` set (the trainer can drop the sample).
"""

from __future__ import annotations

import os
import threading
from typing import Any, Mapping

from .client import JudgeClient
from .rubric import ajudge_rubric, normalize_rubric
from .templates import load_template

_CLIENTS: dict[tuple, JudgeClient] = {}
_LOCK = threading.Lock()


def _client(cfg: Mapping[str, Any]) -> JudgeClient:
    if cfg.get("endpoint"):  # typed judge entry (config/judges/endpoints/registry.yaml), e.g. "rubric"
        from .endpoints import judge_client

        key = ("endpoint", cfg["endpoint"], cfg.get("url"), cfg.get("cache"))
        with _LOCK:
            c = _CLIENTS.get(key)
            if c is None:
                c = _CLIENTS[key] = judge_client(cfg["endpoint"], cfg.get("url"), cache_path=cfg.get("cache"),
                                                 concurrency=cfg.get("concurrency"))
        return c
    url = cfg.get("url") or os.environ.get("OELLM_JUDGE_URL")
    model = cfg.get("model") or os.environ.get("OELLM_JUDGE_MODEL")
    cache = cfg.get("cache") or os.environ.get("OELLM_JUDGE_CACHE")
    ctk = tuple(sorted((cfg.get("chat_template_kwargs") or {}).items()))
    key = (url, model, cache, ctk)
    with _LOCK:
        c = _CLIENTS.get(key)
        if c is None:
            c = JudgeClient(url, model, cache_path=cache, chat_template_kwargs=dict(ctk),
                            concurrency=int(cfg.get("concurrency", 16)),
                            retries=int(cfg.get("retries", 5)),
                            timeout_s=float(cfg.get("timeout_s", 300)))
            _CLIENTS[key] = c
    return c


async def rubric_judge_reward(visible: str, spec: Mapping[str, Any]) -> tuple[float, dict]:
    cfg = dict(spec.get("judge") or {})
    rubric = normalize_rubric(spec["rubric"])
    if not visible.strip():
        return 0.0, {"empty": True, "feedback": "The response was empty."}
    tpl = load_template(cfg.get("template", "rubric_item"))
    try:
        client = _client(cfg)
    except Exception as e:  # noqa: BLE001 - judge endpoint down at discovery
        return 0.0, {"infra_error": f"judge unavailable: {e!r}"[:300]}
    res = await ajudge_rubric(client, tpl, spec["prompt"], visible, rubric)
    info: dict[str, Any] = {"verdicts": res["verdicts"], "unparsed": res["unparsed"],
                            "template": res["template"], "judge": client.model}
    if res.get("errors") and len(res["errors"]) >= res["requests"]:
        info["infra_error"] = res["errors"][0]
        return 0.0, info
    if res.get("errors"):
        info["judge_errors"] = len(res["errors"])
    missed = [it["item"] for it, v in zip(rubric, res["verdicts"]) if not v]
    if missed:
        # ground-truth-free feedback (RLTL;DR): what the rubric wanted and the response lacked
        info["feedback"] = "Missed rubric points: " + " | ".join(missed[:4])
    return res["score"], info


def register(register_verifier) -> None:
    register_verifier("rubric_judge", rubric_judge_reward)
