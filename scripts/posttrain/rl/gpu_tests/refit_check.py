#!/usr/bin/env python3
"""GPU check of the vLLM in-place refit (oellm_nccl / oellm_disk) against an HF reference.

A running vLLM server (scripts/posttrain/rl/vllm_server.sh) serves an HF export. This script, on one more
GPU, plays the trainer:

1. reference: the HF model (trust_remote_code, the export's own modeling code) scores a fixed prompt plus
   the tokens vLLM generates greedily -- vLLM's prompt logprobs (prefill path) and sampled-token logprobs
   (decode path, CUDA graphs unless the server runs eager) must match it within bf16 tolerance;
2. perturb every float tensor of the export except the Engram tables (deterministically), push it to the
   server -- over NCCL from this process (megatron/rl/vllm/nccl.py, vLLM's packed wire format) or as
   safetensors (disk) -- and load the same tensors into the HF model;
3. score again: vLLM must now match the perturbed reference (and no longer the original one).

    python refit_check.py --export <dir> --server http://127.0.0.1:8300 --mode nccl --workers 2

Prints REFIT_CHECK PASS / FAIL lines; exit status 1 on any failure.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "submodules/Megatron-LM"))
from megatron.rl.vllm.weight_sync import VLLMServerControl, _packed_chunks  # noqa: E402

TABLE = ".mixer.table"


def post_json(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{url}: {e.code} {e.read()[:500]!r}") from e


def vllm_score(server: str, prompt: list[int], max_tokens: int) -> tuple[list[int], list[float], list[float]]:
    """(generated ids, decode logprobs, prompt logprobs of tokens 1..) at temperature 0."""
    out = post_json(f"{server}/v1/completions", {
        "model": "policy", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "logprobs": 0,
        "prompt_logprobs": 0, "return_token_ids": True, "skip_special_tokens": False})
    ch = out["choices"][0]
    gen = list(ch["token_ids"])
    dec = [float(x) for x in ch["logprobs"]["token_logprobs"]]
    plp = ch.get("prompt_logprobs") or out.get("prompt_logprobs")
    pro = []
    for i, entry in enumerate(plp[1:], start=1):
        tid = str(prompt[i])
        v = entry[tid] if tid in entry else entry[int(tid)]
        pro.append(float(v["logprob"] if isinstance(v, dict) else v))
    return gen, dec, pro


@torch.no_grad()
def hf_score(model, ids: list[int]) -> torch.Tensor:
    x = torch.tensor([ids], device=next(model.parameters()).device)
    logits = model(x).logits.float()[0, :-1]
    return torch.log_softmax(logits, -1).gather(-1, x[0, 1:, None])[:, 0].cpu()


def load_export(export: Path, device) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    tensors = {}
    for f in sorted(export.glob("*.safetensors")):
        with safe_open(str(f), "pt", device=str(device)) as fh:
            for k in fh.keys():  # noqa: SIM118
                if TABLE not in k:
                    tensors[k] = fh.get_tensor(k)
    return tensors


def perturb(tensors: dict[str, torch.Tensor], scale: float) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(1234)
    out = {}
    for k in sorted(tensors):
        t = tensors[k]
        if t.is_floating_point() and t.numel() > 1 and "sign_table" not in k:
            noise = torch.randn(t.shape, generator=g).to(t.device, torch.float32)
            out[k] = (t.float() * (1 + scale * noise)).to(t.dtype)
        else:
            out[k] = t
    return out


def push_nccl(server: str, tensors: dict[str, torch.Tensor], workers: int, buffer_bytes: int, version: str) -> None:
    from megatron.rl.vllm.nccl import NcclCommunicator, NcclLibrary

    ctl = VLLMServerControl(server)
    uid = NcclLibrary().unique_id()
    init = {"rank_offset": 1, "world_size": 1 + workers, "nccl_unique_id_b64": base64.b64encode(uid).decode(),
            "packed": True, "packed_buffer_size_bytes": buffer_bytes, "packed_num_buffers": 2}
    with ThreadPoolExecutor(1) as exe:
        fut = exe.submit(ctl.post, "/init_weight_transfer_engine", {"init_info": init})
        comm = NcclCommunicator(uid, 0, 1 + workers)
        comm.warmup()
        fut.result()
    items = sorted(tensors.items(), key=lambda it: -it[1].element_size())
    ctl.post("/start_weight_update")
    info = {"names": [n for n, _ in items], "dtype_names": [str(t.dtype).split(".")[-1] for _, t in items],
            "shapes": [list(t.shape) for _, t in items]}
    with ThreadPoolExecutor(1) as exe:
        fut = exe.submit(ctl.post, "/update_weights", {"update_info": info})
        for chunk in _packed_chunks(items, buffer_bytes):
            comm.broadcast(chunk.contiguous(), src=0)
        torch.cuda.current_stream().synchronize()
        fut.result()
    ctl.post("/finish_weight_update", {"weight_version": version})
    ctl.post("/shutdown_weight_transfer_engine")
    comm.destroy()


def push_disk(server: str, tensors: dict[str, torch.Tensor], sync_dir: Path, version: str) -> None:
    from safetensors.torch import save_file

    out = sync_dir / f"v{version}"
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, str(out / "group-00000.safetensors"))
    ctl = VLLMServerControl(server)
    ctl.post("/start_weight_update")
    ctl.post("/update_weights", {"update_info": {"path": str(out), "files": ["group-00000.safetensors"]}})
    ctl.post("/finish_weight_update", {"weight_version": version})


def compare(tag: str, a: torch.Tensor, b: torch.Tensor, tol: float) -> bool:
    d = (a - b).abs().max().item()
    ok = d <= tol
    print(f"REFIT_CHECK {'PASS' if ok else 'FAIL'} {tag}: max |dlogprob| {d:.4f} (tol {tol})", flush=True)
    return ok


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--server", default="http://127.0.0.1:8300")
    p.add_argument("--mode", choices=["nccl", "disk"], default="nccl")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--sync-dir", type=Path, default=None)
    p.add_argument("--buffer-mb", type=int, default=64)
    p.add_argument("--tol", type=float, default=0.08)
    p.add_argument("--scale", type=float, default=0.05)
    p.add_argument("--max-tokens", type=int, default=24)
    p.add_argument("--reset", action="store_true",
                   help="push the export's own weights first (a server an earlier check already refitted)")
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    vocab = json.loads((a.export / "config.json").read_text())["vocab_size"]
    if (a.export / "tokenizer_config.json").exists() and vocab >= 32000:
        tok = AutoTokenizer.from_pretrained(a.export)
        msgs = [{"role": "user", "content": "Name three rivers in Europe and one fact about each."}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
        if hasattr(prompt, "keys"):
            prompt = prompt["input_ids"]
        prompt = [tok.bos_token_id] + list(prompt)
    else:  # a tiny random export (vllm_parity.build_tiny, 1024-token vocabulary): a fixed id prompt
        g = torch.Generator().manual_seed(7)
        prompt = [1] + torch.randint(3, vocab, (47,), generator=g).tolist()
    model = AutoModelForCausalLM.from_pretrained(a.export, trust_remote_code=True, torch_dtype=torch.bfloat16).to(dev)
    model.eval()
    ok = True

    def push(tensors, version):
        # as the trainer does (VLLMWeightSync.pause): drain and drop the KV / prefix cache of the old weights
        VLLMServerControl(a.server).post("/pause?mode=wait")
        try:
            _push(tensors, version)
        finally:
            VLLMServerControl(a.server).post("/resume")

    def _push(tensors, version):
        if a.mode == "nccl":
            push_nccl(a.server, tensors, a.workers, a.buffer_mb * 2**20, version)
        else:
            push_disk(a.server, tensors, a.sync_dir or a.export.parent / "refit_sync", version)

    if a.reset:
        push(load_export(a.export, dev), "0")
    gen, dec, pro = vllm_score(a.server, prompt, a.max_tokens)
    ref = hf_score(model, prompt + gen)
    ok &= compare("before/prefill", torch.tensor(pro), ref[: len(prompt) - 1], a.tol)
    ok &= compare("before/decode", torch.tensor(dec), ref[len(prompt) - 1:], a.tol)
    base_pro = torch.tensor(pro)

    tensors = perturb(load_export(a.export, dev), a.scale)
    push(tensors, "1")
    missing, unexpected = model.load_state_dict({k: v for k, v in tensors.items()}, strict=False)
    stray = [k for k in missing if TABLE not in k and "sign_table" not in k and "token_map" not in k]
    if stray or unexpected:
        print(f"REFIT_CHECK FAIL hf load: missing {stray[:5]} unexpected {list(unexpected)[:5]}")
        ok = False

    gen2, dec2, pro2 = vllm_score(a.server, prompt, a.max_tokens)
    ref2 = hf_score(model, prompt + gen2)
    ok &= compare(f"after-{a.mode}/prefill", torch.tensor(pro2), ref2[: len(prompt) - 1], a.tol)
    ok &= compare(f"after-{a.mode}/decode", torch.tensor(dec2), ref2[len(prompt) - 1:], a.tol)
    moved = (torch.tensor(pro2) - base_pro).abs().max().item()
    changed = moved > 3 * a.tol
    print(f"REFIT_CHECK {'PASS' if changed else 'FAIL'} after-{a.mode}/changed: prompt logprobs moved {moved:.4f}")
    ok &= changed
    print(f"REFIT_CHECK {'ALL PASS' if ok else 'SOME FAILED'} ({a.mode})", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
