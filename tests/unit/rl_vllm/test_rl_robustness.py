"""RL robustness (docs/nucleus_hybrid_posttraining/rl_validation.md): vLLM server failover in the rollout
client, infra-error rollouts, a fault-tolerant weight push, RL checkpoint state (sampler / NGU carry-over /
deadline-cut completions) and the full-async rollout producer. CPU only (mock servers)."""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import random
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("megatron.rl")
from megatron.rl.inference.inference_interface import (  # noqa: E402
    InferenceRequest,
    InferenceUnavailable,
    LLMChatMessage,
    ReturnsRaw,
    ReturnsTokens,
)
from megatron.rl.inference.api import InferenceResponse  # noqa: E402
from megatron.rl.vllm import weight_sync as ws  # noqa: E402

TOKENIZER = Path(os.environ.get("OELLM_AGENT_TOKENIZER",
                                Path.home() / ".cache/oellm/tokenizers/tokenizer-256k-agent"))
TEMPLATE = Path(__file__).resolve().parents[3] / "oellm_autoexp/hf_export/chat_template_oellm.jinja"


# --------------------------------------------------------------------------- rollout client failover


def _remote(httpx, handler, n=2, **kw):
    from megatron.rl.inference.vllm_remote import VLLMRemote

    if not TOKENIZER.exists():
        pytest.skip("no agent tokenizer")
    remote = VLLMRemote(endpoints=[f"http://s{i}:1" for i in range(n)], tokenizer_path=str(TOKENIZER),
                        enable_thinking=False, max_retries=2, health_timeout=1.0, **kw)
    remote._setup()
    remote._tokenizer.chat_template = TEMPLATE.read_text()
    remote.transport = httpx.MockTransport(handler)
    return remote


def _req(content="2+2?"):
    return InferenceRequest(prompt=[LLMChatMessage(role="user", content=content)],
                            generation_args=dict(temperature=1.0, top_p=0.0, top_k=-1, max_tokens=8))


def _ok(httpx):
    return httpx.Response(200, json={"choices": [{
        "text": "", "token_ids": [1000, 20], "finish_reason": "stop",
        "logprobs": {"token_logprobs": [-0.5, -0.25]}}]})


def test_dead_server_is_dropped_and_requests_rerouted():
    httpx = pytest.importorskip("httpx")
    dead = {"s0"}
    hits = []

    def handler(request):
        host = request.url.host
        if host in dead:
            raise httpx.ConnectError("connection refused", request=request)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "policy"}]})
        if request.url.path == "/health":
            return httpx.Response(200)
        hits.append(host)
        return _ok(httpx)

    remote = _remote(httpx, handler, affinity=False)
    remote.model_name = "policy"  # requests (not the model lookup) hit the dead server first

    async def run():
        return await asyncio.gather(*(remote.base_generate(_req(f"q{i}")) for i in range(12)))

    out = asyncio.run(run())
    assert len(out) == 12 and set(hits) == {"s1"}
    assert remote.live_servers() == [1] and 0 in remote._excluded
    stats = remote.infra_stats()
    assert stats["servers_excluded"] == 1 and stats["requests_retried"] >= 1 and stats["servers_live"] == 1
    # a push that reaches s0 again brings it back
    dead.clear()
    remote.set_live_servers([0, 1])
    asyncio.run(run())
    assert set(hits) == {"s0", "s1"}


def test_all_servers_dead_raises_inference_unavailable():
    httpx = pytest.importorskip("httpx")

    def handler(request):
        raise httpx.ConnectError("down", request=request)

    remote = _remote(httpx, handler)
    remote.model_name = "policy"
    with pytest.raises(InferenceUnavailable):
        asyncio.run(remote.base_generate(_req()))
    assert remote.live_servers() == []


def test_transient_5xx_retried_without_dropping_the_server():
    httpx = pytest.importorskip("httpx")
    calls = {"n": 0}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200)
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, text="overloaded")
        return _ok(httpx)

    remote = _remote(httpx, handler, n=1)
    remote.model_name = "policy"
    resp = asyncio.run(remote.base_generate(_req()))
    assert resp.finish_reason == "stop" and remote.live_servers() == [0]
    assert remote.infra_stats()["requests_retried"] == 1


def test_abort_by_weight_push_continues_as_new_segment():
    """pause?mode=abort returns the partial completion with finish_reason abort: the client
    continues it (prompt + partial tokens) and records the new weight epoch."""
    httpx = pytest.importorskip("httpx")
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if len(bodies) == 1:
            remote.set_generation_epoch(5)  # the push happened while this request ran
            return httpx.Response(200, json={"choices": [{
                "text": "", "token_ids": [1000], "finish_reason": "abort",
                "logprobs": {"token_logprobs": [-0.5]}}]})
        return httpx.Response(200, json={"choices": [{
            "text": "", "token_ids": [1001, 20], "finish_reason": "stop",
            "logprobs": {"token_logprobs": [-0.1, -0.2]}}]})

    remote = _remote(httpx, handler, n=1)
    remote.model_name = "policy"
    remote.set_generation_epoch(4)
    resp = asyncio.run(remote.base_generate(_req()))
    assert bodies[1]["prompt"] == bodies[0]["prompt"] + [1000]
    assert resp.logprobs == [-0.5, -0.1, -0.2]
    assert resp.policy_epoch == [(0, 4), (1, 5)]


# --------------------------------------------------------------------------- infra-error rollouts


def test_infra_error_episode_becomes_dropped_rollout():
    from megatron.rl.agent.api import GroupRolloutParams, build_rollout_safely, run_episode_safely
    from megatron.rl.rl_utils import drop_infra_error_rollouts

    async def fail(**_):
        raise InferenceUnavailable("no server")

    async def never(_):
        raise AssertionError("build_rollout must not run for a failed episode")

    params = GroupRolloutParams(run_episode=fail, build_rollout=never)

    async def run():
        ep = await run_episode_safely(params)
        return await build_rollout_safely(params, ep)

    bad = asyncio.run(run())
    assert bad.infra_error.startswith("InferenceUnavailable")
    good = bad.model_copy()
    del good.infra_error
    out, dropped = drop_infra_error_rollouts([[good, bad], [bad]])
    assert dropped == 2 and len(out) == 1 and len(out[0]) == 1


# --------------------------------------------------------------------------- fault-tolerant weight push


class _Server(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"weight_version": self.server.version}).encode())

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n)) if n else None
        self.server.calls.append(self.path)
        if self.path == "/finish_weight_update":
            self.server.version = body["weight_version"]
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *a):
        pass


def _serve(port=0):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Server)
    srv.version, srv.calls = None, []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class _Gatherer:
    last_keys = ["x"]

    def __iter__(self):
        yield None, {"x": torch.ones(2)}


class _Converter:
    def convert(self, g, tensors, keys=None):
        return [("model.x", t) for t in tensors.values()]


def _sync(tmp_path, monkeypatch, servers):
    monkeypatch.setattr(ws.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    sync = ws.VLLMWeightSync.__new__(ws.VLLMWeightSync)
    sync.args = SimpleNamespace(rl_vllm_sync_dir=str(tmp_path), rl_vllm_sync_keep=2)
    sync.mode, sync.rank, sync.version, sync.comm = "disk", 0, 0, None
    sync.gatherer, sync.converter = _Gatherer(), _Converter()
    sync.servers = [ws.VLLMServerControl(f"http://127.0.0.1:{s.server_address[1]}", timeout=5)
                    for s in servers]
    sync.server_workers = [1] * len(servers)
    sync._init_failure_state()
    sync.probe_timeout, sync.server_wait_s = 1.0, 0.0
    return sync


def test_push_skips_dead_server_and_readmits_restarted_one(tmp_path, monkeypatch):
    a, b = _serve(), _serve()
    sync = _sync(tmp_path, monkeypatch, [a, b])
    sync.sync(version=1)
    assert sync.live == [0, 1] and a.version == b.version == "1"
    port = b.server_address[1]
    b.shutdown()
    b.server_close()
    stats = sync.sync(version=2)
    assert sync.live == [0] and any("unreachable" in e for e in stats["events"])
    b2 = _serve(port)  # restarted server (initial weights: version None)
    try:
        stats = sync.sync(version=3)
        assert sync.live == [0, 1] and b2.version == "3"
        b2.version = None  # a restart between two pushes is detected by the version probe
        stats = sync.sync(version=4)
        assert any("restarted" in e for e in stats["events"]) and sync.live == [0, 1]
    finally:
        a.shutdown(), b2.shutdown()


def test_failed_push_is_retried_then_server_dropped(tmp_path, monkeypatch):
    a, b = _serve(), _serve()
    sync = _sync(tmp_path, monkeypatch, [a, b])
    try:
        monkeypatch.setenv("OELLM_RL_TEST_FAIL_PUSH", "1:1")  # fails once: the retry succeeds
        stats = sync.sync(version=1)
        assert sync.live == [0, 1] and b.version == "1" and any("attempt 1" in e for e in stats["events"])
        assert a.calls.count("/finish_weight_update") == 1  # the retry only re-pushes server 1
        monkeypatch.setenv("OELLM_RL_TEST_FAIL_PUSH", "1:1,2:1,2:1")  # both attempts of v2 fail
        sync.sync(version=2)
        assert sync.live == [0] and a.version == "2" and b.version != "2"  # b: refit closed as "aborted"
        with pytest.raises(RuntimeError):
            a.shutdown(), b.shutdown()
            a.server_close(), b.server_close()
            sync.sync(version=3)  # nothing reachable
    finally:
        a.shutdown(), b.shutdown()


# --------------------------------------------------------------------------- RL checkpoint state


class _AlwaysWrong(ReturnsTokens, ReturnsRaw):
    """Deterministic engine: every completion answers \\boxed{-1} (wrong) -> NGU carries prompts."""

    async def base_generate(self, request):
        prompt = [1, 2, 3, len(request.prompt[-1].content) % 50]
        gen = [7, 8, 2]
        return InferenceResponse(response=LLMChatMessage(role="assistant", content="\\boxed{-1}"),
                                 raw_text="x", token_ids=prompt + gen, prompt_length=len(prompt),
                                 logprobs=[-0.1] * len(gen), finish_reason="stop",
                                 policy_epoch=[(0, 0)], kv_cache_epoch=[(0, 0)], num_evictions=0)


def _math_agent(tmp_path):
    from oellm_autoexp.rl.agents import OellmMathAgent

    path = tmp_path / "tasks.jsonl"
    if not path.exists():
        rows = [{"problem": f"What is {i} + {i}?", "answer": str(2 * i), "problem_id": f"p{i}"} for i in range(40)]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return OellmMathAgent(tasks_path=str(path), env_id="math")


def _collect(agent, iface, n=4, k=2):
    from megatron.rl.agent.adaptive_sampling import AdaptiveSamplingConfig, adaptive_grouped_rollouts
    from megatron.rl.agent.api import GroupedRolloutRequest

    cfg = AdaptiveSamplingConfig(ngu_p=1.0, ngu_max_samples=8, ngu_rounds_per_collection=1,
                                 ngu_staleness=1, max_draws_per_group=2)
    req = GroupedRolloutRequest(num_groups=n, rollouts_per_group=k, inference_interface=iface,
                                generation_args={"temperature": 1.0, "max_tokens": 8}, adaptive=cfg)

    async def run():
        return [g async for g in adaptive_grouped_rollouts(agent, req)]

    return asyncio.run(run())


def test_rl_state_roundtrip_continues_exactly(tmp_path):
    from megatron.rl import rl_state
    from megatron.rl.agent.adaptive_sampling import PromptState

    iface = _AlwaysWrong()
    a = _math_agent(tmp_path)
    _collect(a, iface)
    _collect(a, iface)
    assert a._ngu_pending, "the test needs carried prompts"
    # a deadline-cut completion waiting to be resumed
    cut_ep = SimpleNamespace(responses=[asyncio.run(iface.base_generate(_req()))], conversation=[])
    from megatron.rl.agent.api import EpisodeResult
    a._ngu_pending[0].round_cut = [(EpisodeResult(responses=cut_ep.responses, conversation=[]), 1)]
    random.random()
    blob = rl_state.dumps(a)
    b = _math_agent(tmp_path)
    rl_state.restore(b, blob)
    assert rl_state.digest(rl_state.dumps(b)) == rl_state.digest(blob)
    assert all(isinstance(s, PromptState) and s.params is None for s in b._ngu_pending)
    assert b._ngu_pending[0].round_cut[0][0].responses[0].token_ids == cut_ep.responses[0].token_ids
    # drop the synthetic cut on both, then the next collection is identical
    a._ngu_pending[0].round_cut = []
    b._ngu_pending[0].round_cut = []
    ga, gb = _collect(a, iface), _collect(b, iface)
    ids = lambda gs: [[(r.problem_id, r.trajectory) for r in g] for g in gs]  # noqa: E731
    assert ids(ga) == ids(gb)
    assert rl_state.digest(rl_state.dumps(a)) == rl_state.digest(rl_state.dumps(b))
    assert a._train.sample() == b._train.sample()


def test_rl_state_rejects_changed_task_set(tmp_path):
    from megatron.rl import rl_state

    a = _math_agent(tmp_path)
    a._train.sample()
    blob = rl_state.dumps(a)
    b = _math_agent(tmp_path)
    b._train.tasks = b._train.tasks[:-1]
    with pytest.raises(ValueError):
        rl_state.restore(b, blob)


# --------------------------------------------------------------------------- async producer


def test_async_producer_order_bound_and_snapshots():
    from megatron.rl.async_rollouts import AsyncRolloutProducer

    started = []

    def collect(loop):
        started.append(time.time())
        loop.run_until_complete(asyncio.sleep(0.01))
        return [len(started)]

    p = AsyncRolloutProducer(collect=collect, snapshot=lambda: str(len(started)).encode(),
                             stats=lambda: {}, epoch=lambda: 0, max_ahead=2)
    time.sleep(0.3)
    assert len(started) == 2  # bounded: two batches ahead, then it waits
    batches = [p.take() for _ in range(4)]
    assert [b.groups for b in batches] == [[1], [2], [3], [4]]
    assert batches[0].snapshot == b"1"
    time.sleep(0.2)
    assert len(started) == 6
    p.stop()


def test_async_producer_error_reaches_trainer():
    from megatron.rl.async_rollouts import AsyncRolloutProducer

    def collect(loop):
        raise ValueError("boom")

    p = AsyncRolloutProducer(collect=collect, snapshot=lambda: None, stats=lambda: {},
                             epoch=lambda: 0, max_ahead=1)
    with pytest.raises(RuntimeError, match="boom"):
        p.take()


# --------------------------------------------------------------------------- MTP head in the weight push


def test_mtp_head_pushed_only_on_request(monkeypatch):
    """mtp.* tensors form their own gather group after the decoder layers (OELLM_RL_PUSH_MTP=1) and the
    converter routes them through export_ambitious.convert_mtp; by default they stay on the trainer."""
    g = ws.CheckpointLayoutGatherer.__new__(ws.CheckpointLayoutGatherer)
    sd = {"embedding.word_embeddings.weight": torch.ones(2), "decoder.layers.0.x": torch.ones(1),
          "decoder.layers.1.x": torch.ones(1), "mtp.layers.0.enorm.weight": torch.ones(1)}
    g._state_dict = lambda: dict(sd)
    g.rank, g.ep_rank, g.local_experts, g.ep_size = 0, 0, 0, 1
    monkeypatch.delenv("OELLM_RL_PUSH_MTP", raising=False)
    assert [grp for grp, _ in g] == [None, 0, 1]
    monkeypatch.setenv("OELLM_RL_PUSH_MTP", "1")
    groups = list(g)
    assert [grp for grp, _ in groups] == [None, 0, 1, "mtp"] and list(groups[-1][1]) == ["mtp.layers.0.enorm.weight"]

    from oellm_autoexp.hf_export import inmemory

    seen = {}

    def fake_convert_mtp(t, cfg, m, add, cast, tcast, expert_dtype, table=True):
        seen.update(table=table, keys=sorted(t))
        add("mtp.layers.0.enorm.weight", t["mtp.layers.0.enorm.weight"])

    monkeypatch.setattr(inmemory.ea, "convert_mtp", fake_convert_mtp)
    conv = inmemory.AmbitiousConverter.__new__(inmemory.AmbitiousConverter)
    conv.args, conv.m, conv.cast, conv.expert_dtype, conv.cfg = SimpleNamespace(), {}, torch.bfloat16, "bf16", {"block_types": []}
    out = conv.convert("mtp", dict(groups[-1][1]))
    assert [n for n, _ in out] == ["mtp.layers.0.enorm.weight"] and seen["table"] is False
    assert inmemory.AmbitiousConverter.skip("mtp.layers.0.mtp_model_layer.layers.1.table")
