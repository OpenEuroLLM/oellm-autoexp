#!/usr/bin/env python3
"""GPU check of the vLLM in-place refit (oellm_nccl / oellm_disk) against an HF reference.

A running vLLM server (scripts/posttrain/rl/vllm_server.sh) serves an HF export. This script, on one more
GPU, plays the trainer:

1. perturb every float tensor of the export except the Engram tables (deterministically), push it to the
   server -- over NCCL from this process (megatron/rl/vllm/nccl.py, vLLM's packed wire format) or as
   safetensors (disk);
2. write the same perturbed weights as an export of their own and start a FRESH vLLM server on it (another
   GPU, same kernels and settings);
3. the refitted server must score a fixed prompt plus its greedy continuation like the fresh one: prompt
   logprobs (prefill path) and decode logprobs (CUDA graphs unless eager) within --tol, identical greedy
   tokens -- and differently from before the push. The HF model (the export's own modeling code) is scored
   too, as information only: per-token parity on a random tiny model is dominated by MoE routing flips.

    python refit_check.py --export <dir> --server http://127.0.0.1:8300 --mode nccl --workers 2 --fresh-gpu 3

MTP drafter (``--mtp``, an export with ``mtp.*`` served with ``--speculative-config '{"method":"mtp",...}'`` in
RL_VLLM_EXTRA_ARGS, so the fresh server runs it too): the server is first pushed the perturbed weights WITHOUT
``mtp.*`` (control: a stale drafter), then with them. Over --mtp-prompts greedy requests (one at a time) the
refitted server must match the fresh one in greedy tokens and in the speculative-decoding counters (drafts,
accepted tokens per position) exactly -- the drafter proposes the same tokens -- and the control's acceptance
should differ (the pushed drafter weights matter).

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


def spec_counters(server: str) -> dict[str, float]:
    """The speculative-decoding counters of a server's Prometheus /metrics (summed over engines)."""
    import re

    with urllib.request.urlopen(f"{server}/metrics", timeout=60) as r:
        text = r.read().decode()
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = re.match(r"(vllm:spec_decode_num_(?:draft_tokens|accepted_tokens|accepted_tokens_per_pos|drafts))"
                     r"(?:_total)?(\{[^}]*\})? ([0-9.eE+-]+)$", line)
        if not m:
            continue
        pos = re.search(r'position="(\d+)"', m.group(2) or "")
        key = m.group(1) + (f"[{pos.group(1)}]" if pos else "")
        out[key] = out.get(key, 0.0) + float(m.group(3))
    return out


def spec_run(server: str, prompts: list[list[int]], max_tokens: int) -> tuple[list[list[int]], dict[str, float]]:
    """Greedy continuations of ``prompts`` (one request at a time) and the spec-decode counter deltas."""
    c0 = spec_counters(server)
    gens = []
    for pr in prompts:
        out = post_json(f"{server}/v1/completions", {
            "model": "policy", "prompt": pr, "max_tokens": max_tokens, "temperature": 0.0, "ignore_eos": True,
            "return_token_ids": True, "skip_special_tokens": False})
        gens.append(list(out["choices"][0]["token_ids"]))
    c1 = spec_counters(server)
    return gens, {k: c1[k] - c0.get(k, 0.0) for k in sorted(c1)}


def acceptance(d: dict[str, float]) -> str:
    drafts = d.get("vllm:spec_decode_num_drafts", 0.0) or 1.0
    per = [round(v / drafts, 4) for k, v in sorted(d.items()) if "per_pos[" in k]
    return (f"drafts {d.get('vllm:spec_decode_num_drafts', 0):.0f}, accepted "
            f"{d.get('vllm:spec_decode_num_accepted_tokens', 0):.0f}, mean accepted length "
            f"{1 + d.get('vllm:spec_decode_num_accepted_tokens', 0) / drafts:.4f}, per position {per}")


@torch.no_grad()
def hf_score(model, ids: list[int]) -> torch.Tensor:
    x = torch.tensor([ids], device=next(model.parameters()).device)
    logits = model(x).logits.float()[0, :-1]
    return torch.log_softmax(logits, -1).gather(-1, x[0, 1:, None])[:, 0].cpu()


def load_export(export: Path, device, keep_tables: bool = False) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    tensors = {}
    for f in sorted(export.glob("*.safetensors")):
        with safe_open(str(f), "pt", device=str(device)) as fh:
            for k in fh.keys():  # noqa: SIM118
                if keep_tables or TABLE not in k:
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


def write_export(src: Path, tensors: dict[str, torch.Tensor], out: Path) -> Path:
    """src's config / code / tokenizer + its tensors with ``tensors`` replacing theirs, as one shard."""
    import shutil

    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copy2(f, out / f.name)
    full = {k: v.cpu() for k, v in load_export(src, "cpu", keep_tables=True).items()}
    full.update({k: v.cpu() for k, v in tensors.items()})
    save_file({k: v.contiguous() for k, v in full.items()}, str(out / "model.safetensors"), metadata={"format": "pt"})
    return out


def start_fresh_server(export: Path, gpu: int, port: int, log: Path):
    import subprocess

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), RL_VLLM_DP="1",
               RL_VLLM_MAX_MODEL_LEN=os.environ.get("REFIT_FRESH_MAX_MODEL_LEN", "4096"),
               RL_VLLM_GPU_MEM=os.environ.get("REFIT_FRESH_GPU_MEM", "0.5"))
    script = Path.cwd() / "scripts/posttrain/rl/vllm_server.sh"  # run from the repo / snapshot root
    if not script.exists():
        script = ROOT / "scripts/posttrain/rl/vllm_server.sh"
    proc = subprocess.Popen(["bash", str(script), str(export), str(port)],
                            stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    import time

    url = f"http://127.0.0.1:{port}/health"
    for _ in range(180):  # 900 s; a server that exited fails at once (e.g. not enough free GPU memory)
        if proc.poll() is not None:
            raise RuntimeError(f"the fresh server exited ({proc.returncode}); see {log}")
        try:
            with urllib.request.urlopen(url, timeout=5):
                return proc
        except Exception:  # noqa: BLE001
            time.sleep(5)
    stop_server(proc)
    raise RuntimeError(f"the fresh server did not become healthy in 900 s; see {log}")


def stop_server(proc) -> None:
    import signal

    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=60)
    except Exception:  # noqa: BLE001
        os.killpg(proc.pid, signal.SIGKILL)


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
    p.add_argument("--tol", type=float, default=0.02, help="refit vs fresh server (same kernels, same weights)")
    p.add_argument("--scale", type=float, default=0.05)
    p.add_argument("--max-tokens", type=int, default=24)
    p.add_argument("--fresh-gpu", type=int, default=3, help="GPU for the fresh server on the perturbed export")
    p.add_argument("--fresh-port", type=int, default=8399)
    p.add_argument("--hf", action="store_true", help="also score with the HF model (information only)")
    p.add_argument("--mtp", action="store_true", help="also check the MTP drafter refit (see the docstring)")
    p.add_argument("--mtp-prompts", type=Path, default=None,
                   help="JSON list of token-id prompts for the drafter check (default: 16 random-id prompts)")
    p.add_argument("--mtp-n", type=int, default=16)
    p.add_argument("--mtp-max-tokens", type=int, default=64)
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
    gen0, dec0, pro0 = vllm_score(a.server, prompt, a.max_tokens)

    tensors = perturb(load_export(a.export, dev), a.scale)
    if a.mtp:
        if a.mtp_prompts:
            mprompts = [list(map(int, x)) for x in json.loads(a.mtp_prompts.read_text())][: a.mtp_n]
        else:
            g = torch.Generator().manual_seed(11)
            mprompts = [torch.randint(3, vocab, (48,), generator=g).tolist() for _ in range(a.mtp_n)]
        n_mtp = sum(k.startswith("mtp.") for k in tensors)
        print(f"REFIT_INFO mtp: {n_mtp} mtp.* tensors, {len(mprompts)} prompts x {a.mtp_max_tokens} tokens")
        if n_mtp == 0:
            print("REFIT_CHECK FAIL mtp: the export has no mtp.* tensors")
            ok = False
        _, acc0 = spec_run(a.server, mprompts, a.mtp_max_tokens)
        print(f"REFIT_INFO mtp/before push: {acceptance(acc0)}")
        push({k: v for k, v in tensors.items() if not k.startswith("mtp.")}, "1c")  # control: stale drafter
        genc, accc = spec_run(a.server, mprompts, a.mtp_max_tokens)
        print(f"REFIT_INFO mtp/control (target pushed, drafter stale): {acceptance(accc)}")
    push(tensors, "1")
    gen1, dec1, pro1 = vllm_score(a.server, prompt, a.max_tokens)
    if a.mtp:
        genm1, accm1 = spec_run(a.server, mprompts, a.mtp_max_tokens)
        print(f"REFIT_INFO mtp/refit (target + drafter pushed): {acceptance(accm1)}")

    work = (a.sync_dir or a.export.parent / "refit_sync") / f"fresh_{a.mode}_{a.export.name}"
    fresh_export = write_export(a.export, tensors, work / "export")
    proc = start_fresh_server(fresh_export, a.fresh_gpu, a.fresh_port, work / "fresh_server.log")
    try:
        genf, decf, prof = vllm_score(f"http://127.0.0.1:{a.fresh_port}", prompt, a.max_tokens)
        # the fresh server's logprobs of the refitted server's continuation (teacher-forced)
        _, _, prof_on1 = vllm_score(f"http://127.0.0.1:{a.fresh_port}", prompt + gen1, 1)
        if a.mtp:
            genmf, accmf = spec_run(f"http://127.0.0.1:{a.fresh_port}", mprompts, a.mtp_max_tokens)
            print(f"REFIT_INFO mtp/fresh server on the perturbed export: {acceptance(accmf)}")
    finally:
        stop_server(proc)

    ok &= compare(f"{a.mode}/prefill refit == fresh", torch.tensor(pro1), torch.tensor(prof), a.tol)
    n = len(prompt) - 1
    same = gen1 == genf
    if same:  # both decode paths on the same tokens
        ok &= compare(f"{a.mode}/decode refit == fresh", torch.tensor(dec1), torch.tensor(decf), a.tol)
    else:  # the fresh server's prefill on the refitted server's tokens (prefill vs decode numerics)
        ok &= compare(f"{a.mode}/decode refit == fresh (teacher-forced)", torch.tensor(dec1),
                      torch.tensor(prof_on1[n:n + len(dec1)]), 5 * a.tol)
    print(f"REFIT_CHECK {'PASS' if same else 'FAIL'} {a.mode}/greedy refit == fresh: "
          f"{'identical' if same else f'first mismatch at {next(i for i, (x, y) in enumerate(zip(gen1, genf)) if x != y) if any(x != y for x, y in zip(gen1, genf)) else min(len(gen1), len(genf))}'}")
    ok &= same
    moved = (torch.tensor(pro1) - torch.tensor(pro0)).abs().max().item()
    changed = moved > 10 * a.tol
    print(f"REFIT_CHECK {'PASS' if changed else 'FAIL'} {a.mode}/changed: prompt logprobs moved {moved:.4f}")
    ok &= changed

    if a.mtp:
        same_g = sum(x == y for x, y in zip(genm1, genmf))
        print(f"REFIT_CHECK {'PASS' if same_g == len(mprompts) else 'FAIL'} mtp/greedy refit == fresh: "
              f"{same_g}/{len(mprompts)} identical")
        ok &= same_g == len(mprompts)
        same_acc = accm1 == accmf
        print(f"REFIT_CHECK {'PASS' if same_acc else 'FAIL'} mtp/drafter refit == fresh (spec-decode counters "
              f"identical): refit {acceptance(accm1)} | fresh {acceptance(accmf)}")
        ok &= same_acc
        # the control (stale drafter) on the same target weights: other drafts -> other counters
        stale_differs = accc != accmf
        print(f"REFIT_CHECK {'PASS' if stale_differs else 'FAIL'} mtp/drafter weights matter: control "
              f"{acceptance(accc)} vs fresh {acceptance(accmf)}; control greedy == fresh "
              f"{sum(x == y for x, y in zip(genc, genmf))}/{len(mprompts)}")
        ok &= stale_differs

    if a.hf:  # information only (routing flips on random tiny models)
        model = AutoModelForCausalLM.from_pretrained(fresh_export, trust_remote_code=True,
                                                     torch_dtype=torch.bfloat16).to(dev).eval()
        ref = hf_score(model, prompt + gen1)
        d = (torch.tensor(pro1) - ref[:n])
        print(f"REFIT_INFO hf vs refit prefill: mean {d.mean().item():+.4f} max |d| {d.abs().max().item():.3f}")
    print(f"REFIT_CHECK {'ALL PASS' if ok else 'SOME FAILED'} ({a.mode})", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
