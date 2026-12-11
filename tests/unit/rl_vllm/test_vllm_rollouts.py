"""CPU tests of the trainer side of RL with vLLM rollouts (Megatron megatron/rl/vllm, megatron/rl/inference/
vllm_remote.py): endpoint parsing, vLLM's packed wire format, the expert ordering of the gather, the remote
inference interface against a mocked server, and a disk weight push against a stub control server.
The GPU paths (NCCL push, the vLLM refit, Megatron's gather) run in scripts/posttrain/rl/gpu_tests/."""

from __future__ import annotations

import asyncio
import http.server
import json
import math
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("megatron.rl")
from megatron.rl.inference.inference_interface import InferenceRequest, LLMChatMessage  # noqa: E402
from megatron.rl.vllm import weight_sync as ws  # noqa: E402

TOKENIZER = Path(os.environ.get("OELLM_AGENT_TOKENIZER",
                                Path.home() / ".cache/oellm/tokenizers/tokenizer-256k-agent"))


def test_parse_endpoints(tmp_path):
    assert ws.parse_endpoints("http://a:1/, http://b:2 2", 4) == [("http://a:1", 4), ("http://b:2", 2)]
    f = tmp_path / "eps"
    f.write_text("# servers\nhttp://n1:8300 4\n\nhttp://n2:8300\n")
    assert ws.parse_endpoints(f"@{f}", 1) == [("http://n1:8300", 4), ("http://n2:8300", 1)]
    with pytest.raises(ValueError):
        ws.parse_endpoints("", 4)


def _consumer_chunk_sizes(meta, buffer_bytes):
    """vLLM's packed_nccl_broadcast_consumer chunking (packed_tensor.py), re-implemented from its loop."""
    sizes, cur = [], 0
    for shape, dtype in meta:
        cur += math.prod(shape) * dtype.itemsize
        if cur > buffer_bytes:
            sizes.append(cur)
            cur = 0
    if cur:
        sizes.append(cur)
    return sizes


@pytest.mark.parametrize("buffer_bytes", [64, 100, 1000, 10**6])
def test_packed_chunks_match_vllm_consumer(buffer_bytes):
    g = torch.Generator().manual_seed(0)
    items = []
    for i in range(23):
        shape = (int(torch.randint(1, 9, (1,), generator=g)), int(torch.randint(1, 7, (1,), generator=g)))
        dtype = [torch.bfloat16, torch.float32, torch.uint8][i % 3]
        items.append((f"t{i}", torch.randn(shape, generator=g).to(dtype)))
    items.sort(key=lambda it: -it[1].element_size())  # as VLLMWeightSync._sync_nccl sends them
    chunks = list(ws._packed_chunks(items, buffer_bytes))
    expect = _consumer_chunk_sizes([(t.shape, t.dtype) for _, t in items], buffer_bytes)
    assert [c.numel() for c in chunks] == expect
    # the bytes are the tensors in order (what unpack_tensor views back)
    flat = torch.cat(chunks)
    off = 0
    for _, t in items:
        n = t.numel() * t.element_size()
        back = flat[off:off + n].view(t.dtype).view(t.shape)
        assert torch.equal(back, t)
        off += n


def test_local_expert_ordering():
    # EP rank 2 of 4 with 8 local experts holds global ids 16..23: same local order on every rank
    keys = ["decoder.layers.3.mlp.experts.linear_fc1.weight17_v", "decoder.layers.3.mlp.experts.linear_fc2.weight16",
            "decoder.layers.3.mlp.router.weight", "decoder.layers.3.mlp.experts.linear_fc1.weight16_w"]
    order = sorted(keys, key=lambda k: ws._local_expert_key(k, 16))
    other = [k.replace("weight16", "weight0").replace("weight17", "weight1") for k in keys]
    order0 = sorted(other, key=lambda k: ws._local_expert_key(k, 0))
    assert [ws._local_expert_key(k, 16) for k in order] == [ws._local_expert_key(k, 0) for k in order0]
    assert ws._normalize("module.module.decoder.layers.0.x") == "decoder.layers.0.x"


# --------------------------------------------------------------------------- remote interface


@pytest.mark.skipif(not TOKENIZER.exists(), reason="agent tokenizer not available")
def test_vllm_remote_roundtrip():
    httpx = pytest.importorskip("httpx")
    from megatron.rl.inference.vllm_remote import VLLMRemote

    seen = {}

    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "policy"}]})
        body = json.loads(request.content)
        seen.update(body)
        gen = [1000, 1001, 20]  # ... <|im_end|>
        return httpx.Response(200, json={"choices": [{
            "text": "", "token_ids": gen, "finish_reason": "stop",
            "logprobs": {"token_logprobs": [-0.5, -0.25, -0.125]}}]})

    template = Path(__file__).resolve().parents[3] / "oellm_autoexp/hf_export/chat_template_oellm.jinja"
    if not template.exists():
        pytest.skip("no chat template in the repo yet")
    remote = VLLMRemote(endpoints=["http://a:1", "http://b:2"], tokenizer_path=str(TOKENIZER),
                        enable_thinking=False)
    remote._setup()
    remote._tokenizer.chat_template = template.read_text()  # the served export carries it
    remote.transport = httpx.MockTransport(handler)
    remote.set_generation_epoch(7)
    req = InferenceRequest(prompt=[LLMChatMessage(role="user", content="2+2?")],
                           # a dict: Megatron-RL imports its own GenericGenerationArgs as megatron.rl.__init__
                           generation_args=dict(temperature=1.0, top_p=0.0, top_k=-1, max_tokens=64))
    resp = asyncio.run(remote.base_generate(req))
    prompt = remote.render(req)
    assert seen["prompt"] == prompt and seen["model"] == "policy" and seen["logprobs"] == 0
    assert seen["top_p"] == 1.0 and seen["return_token_ids"] is True
    assert 20 in seen["stop_token_ids"]  # <|im_end|>
    eod = remote._tokenizer.eos_token_id  # appended after <|im_end|>, no inference logprob for it
    assert resp.token_ids == prompt + [1000, 1001, 20, eod]
    assert resp.prompt_length == len(prompt) and resp.logprobs == [-0.5, -0.25, -0.125]
    assert resp.policy_epoch == [(0, 7)] and not resp.response.content.endswith("<|im_end|>")
    tok = remote._tokenizer
    assert prompt[0] == tok.bos_token_id and tok.convert_tokens_to_ids("<|im_start|>") in prompt


# --------------------------------------------------------------------------- disk push


class _Stub(http.server.BaseHTTPRequestHandler):
    calls: list = []
    version = None

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n)) if n else None
        type(self).calls.append((self.path, body))
        if self.path == "/finish_weight_update":
            type(self).version = body["weight_version"]
        if self.path == "/update_weights":
            from safetensors import safe_open

            info = body["update_info"]
            names = []
            for f in info["files"]:
                with safe_open(os.path.join(info["path"], f), "pt") as fh:
                    names += list(fh.keys())
            type(self).calls.append(("loaded", sorted(names)))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{}")

    def do_GET(self):  # noqa: N802  (/weight_info: the push's health probe)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"weight_version": type(self).version}).encode())

    def log_message(self, *a):
        pass


class _FakeGatherer:
    last_keys = ["embedding.word_embeddings.weight", "decoder.layers.0.x"]

    def __iter__(self):
        yield None, {"embedding.word_embeddings.weight": torch.ones(4, 2)}
        yield 0, {"decoder.layers.0.x": torch.zeros(3)}


class _FakeConverter:
    def convert(self, g, tensors, keys=None):
        return [(("model.embed" if g is None else f"model.layers.{g}.x"), t) for t in tensors.values()]


def test_disk_push(tmp_path, monkeypatch):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    _Stub.calls = []
    monkeypatch.setattr(ws.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    sync = ws.VLLMWeightSync.__new__(ws.VLLMWeightSync)
    sync.args = SimpleNamespace(rl_vllm_sync_dir=str(tmp_path), rl_vllm_sync_keep=1)
    sync.mode, sync.rank, sync.version, sync.comm = "disk", 0, 0, None
    sync.gatherer, sync.converter = _FakeGatherer(), _FakeConverter()
    sync.servers = [ws.VLLMServerControl(url)]
    sync.server_workers = [1]
    sync._init_failure_state()
    torch_cuda_is_cuda = torch.Tensor.is_cuda
    try:
        sync.sync(version=3)
        sync.sync(version=4)
    finally:
        srv.shutdown()
    paths = [c[0] for c in _Stub.calls if c[0] != "loaded"]
    assert paths == ["/start_weight_update", "/update_weights", "/finish_weight_update"] * 2
    loaded = [c[1] for c in _Stub.calls if c[0] == "loaded"]
    assert loaded == [["model.embed", "model.layers.0.x"]] * 2
    assert sorted(os.listdir(tmp_path)) == ["v000004"]  # sync_keep 1 prunes v000003
    finish = [c[1] for c in _Stub.calls if c[0] == "/finish_weight_update"]
    assert finish == [{"weight_version": "3"}, {"weight_version": "4"}]
    del torch_cuda_is_cuda


def test_nccl_dtype_table():
    from megatron.rl.vllm import nccl

    # ncclDataType_t values (nccl.h)
    assert nccl._DTYPES[torch.bfloat16] == 9 and nccl._DTYPES[torch.float32] == 7
    assert nccl._DTYPES[torch.uint8] == 1 and nccl.NCCL_UNIQUE_ID_BYTES == 128


@pytest.mark.skipif(not TOKENIZER.exists(), reason="agent tokenizer not available")
def test_insight_sft_sample_spans_and_hint_conditioning():
    """RLTL;DR: the SFT sample's mask covers exactly the insight tokens; a hinted episode renders the
    insights as user messages after the task (the same text the SFT sample trains)."""
    from megatron.rl.agent.reward_only_agent import RewardOnlyAgent, hint_message
    from megatron.rl.inference.vllm_remote import VLLMRemote

    remote = VLLMRemote(endpoints=["http://a:1"], tokenizer_path=str(TOKENIZER), enable_thinking=True)
    remote._setup()
    if not remote._tokenizer.chat_template:  # the exports carry our template; the bare tokenizer may not
        remote._tokenizer.chat_template = (Path(__file__).resolve().parents[3] / "oellm_autoexp/hf_export"
                                           / "chat_template_oellm.jinja").read_text()
    task = [LLMChatMessage(role="user", content="Compute 2+2.")]
    ids, mask = remote.insight_sft_sample(task, ["Add the numbers.", "Box the result."])
    assert len(ids) == len(mask) and ids[-1] == remote._tokenizer.eos_token_id
    spans, cur = [], []
    for t, m in zip(ids, mask):
        if m:
            cur.append(t)
        elif cur:
            spans.append(cur)
            cur = []
    tok = remote._tokenizer
    assert [tok.decode(s) for s in spans] == ["Add the numbers.", "Box the result."]
    text = tok.decode(ids)
    assert text.count("Hint on what went wrong: ") == 2 and "Compute 2+2." in text

    seen = []

    class Agent(RewardOnlyAgent):
        async def get_prompt(self, validation):
            return task, {}

        async def get_reward(self, response, golden, finish_reason):
            return 0.0

        async def get_rollout_response(self, request, inference_request):
            seen.append(inference_request)
            from megatron.rl.inference.inference_interface import InferenceResponse

            return InferenceResponse(response=LLMChatMessage(role="assistant", content="4"),
                                     finish_reason="stop", policy_epoch=[(0, 0)],
                                     kv_cache_epoch=[(0, 0)], num_evictions=0)

    from megatron.rl.agent.api import GroupedRolloutRequest

    agent = Agent()
    req = GroupedRolloutRequest(num_groups=1, rollouts_per_group=1, inference_interface=remote)
    params = asyncio.run(agent.prepare_group_rollout(req))
    asyncio.run(params.run_episode(hints=["Add the numbers."]))
    msgs = seen[-1].prompt
    assert [m.role for m in msgs] == ["user", "user"]
    assert msgs[1].content == hint_message(1, "Add the numbers.")


def test_vllm_remote_prefix_affinity():
    """GRPO samples of one prompt and the turns of one episode (affinity_key) go to the same server
    and data-parallel engine (X-data-parallel-rank); an overloaded slot falls back to the least
    loaded one."""
    httpx = pytest.importorskip("httpx")
    from megatron.rl.inference.vllm_remote import VLLMRemote

    hits = []

    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "policy"}]})
        hits.append((request.url.host, request.headers.get("X-data-parallel-rank")))
        return httpx.Response(200, json={"choices": [{
            "text": "", "token_ids": [1000, 20], "finish_reason": "stop",
            "logprobs": {"token_logprobs": [-0.5, -0.25]}}]})

    remote = VLLMRemote(endpoints=["http://a:1", "http://b:2", "http://c:3"],
                        tokenizer_path=str(TOKENIZER), enable_thinking=False, dp_ranks=4)
    remote._setup()
    template = Path(__file__).resolve().parents[3] / "oellm_autoexp/hf_export/chat_template_oellm.jinja"
    remote._tokenizer.chat_template = template.read_text()
    remote.transport = httpx.MockTransport(handler)
    remote.max_concurrency = 64
    gen = dict(temperature=1.0, top_p=0.0, top_k=-1, max_tokens=8)

    def req(content, key=None):
        return InferenceRequest(prompt=[LLMChatMessage(role="user", content=content)],
                                generation_args=gen, affinity_key=key)

    async def group(content, n=8, key=None):
        await asyncio.gather(*(remote.base_generate(req(content, key)) for _ in range(n)))

    asyncio.run(group("prompt A"))
    assert len(set(hits)) == 1 and hits[0][1] is not None  # one server, one DP engine
    hits.clear()
    # one episode: different prompts per turn, same key -> same slot
    for turn in range(5):
        asyncio.run(remote.base_generate(req("history " * (turn + 1), key="episode-1")))
    assert len(set(hits)) == 1
    hits.clear()
    # many prompts spread over the 12 slots
    async def many():
        await asyncio.gather(*(remote.base_generate(req(f"prompt {i}")) for i in range(200)))

    asyncio.run(many())
    assert len(set(hits)) >= 10
    # overload: the preferred slot more than affinity_slack above the least loaded -> fallback
    key = "episode-2"
    pref = remote._pick(key)
    remote._slot_inflight[pref] = remote.affinity_slack + 1
    assert remote._pick(key) != pref
    remote._slot_inflight[pref] = 0
    remote.affinity = False
    assert remote._pick(key) == min(range(12), key=lambda j: remote._slot_inflight[j])
