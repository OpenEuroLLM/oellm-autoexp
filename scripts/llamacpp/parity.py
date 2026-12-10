#!/usr/bin/env python3
"""llama.cpp vs the HF reference (modeling_oellm_ambitious, CPU, fp32) on an oellm_ambitious export.

    python scripts/llamacpp/parity.py <hf export> <model.gguf> [--gen 50] [--chunks 512 7 1] [--kv f32]

Per prompt: the HF greedy continuation (--gen tokens) is appended, then
  * teacher forcing: llama.cpp logits of the whole sequence, fed in chunks of each --chunks size (512: one-shot prefill,
    7: chunked prefill, 1: token-by-token decode = the CKDA / Engram / KV state across ubatches), against the HF one-shot
    logits: max |dlogit|, max |dlogprob|, top-1 agreement;
  * free generation: llama.cpp's own greedy tokens against HF's.
Needs llama_logits (scripts/llamacpp/build.sh). Run with CUDA_VISIBLE_DEVICES= so the FLA CKDA layer takes its torch path; LLAMA_CUDA_VISIBLE_DEVICES=0 LLAMA_NGL=99
gives the GPU back to llama.cpp.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = [
    "The quick brown fox jumps over the lazy dog. Paris is the capital of",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "Die Hauptstadt von Deutschland ist Berlin, und die von Frankreich ist",
    "<|im_start|>user\nWhat is 17 * 23?<|im_end|>\n<|im_start|>assistant\n<think>",
]


def read_out(path):
    with open(path, "rb") as f:
        n_prompt, n_gen, n_vocab = np.frombuffer(f.read(12), dtype=np.int32)
        logits = np.frombuffer(f.read(4 * (n_prompt + n_gen) * n_vocab), dtype=np.float32).reshape(-1, n_vocab)
        gen = np.frombuffer(f.read(4 * n_gen), dtype=np.int32)
    return logits, gen


def run_llama(binary, gguf, ids, chunk, n_gen, kv, threads):
    with tempfile.TemporaryDirectory() as d:
        tf, of = Path(d) / "t.txt", Path(d) / "o.bin"
        tf.write_text(" ".join(map(str, ids)))
        env = dict(os.environ)
        if "LLAMA_CUDA_VISIBLE_DEVICES" in env:  # the HF reference runs with the GPUs hidden (FLA's torch path)
            env["CUDA_VISIBLE_DEVICES"] = env["LLAMA_CUDA_VISIBLE_DEVICES"]
        r = subprocess.run([str(binary), str(gguf), str(tf), str(of), str(chunk), str(n_gen), str(threads), kv],
                           capture_output=True, text=True, env=env)
        if r.returncode != 0:
            sys.exit(f"llama_logits failed:\n{r.stderr[-3000:]}")
        return read_out(of)


def compare(ref, got):
    ref = ref.astype(np.float64)
    got = got.astype(np.float64)
    d = np.abs(ref - got)
    lr = ref - np.logaddexp.reduce(ref, axis=-1, keepdims=True)
    lg = got - np.logaddexp.reduce(got, axis=-1, keepdims=True)
    return {"max_dlogit": float(d.max()), "mean_dlogit": float(d.mean()),
            "max_dlogprob": float(np.abs(lr - lg).max()),
            "top1": float((ref.argmax(-1) == got.argmax(-1)).mean()),
            "logit_scale": float(np.abs(ref).max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf")
    ap.add_argument("gguf")
    ap.add_argument("--gen", type=int, default=50)
    ap.add_argument("--chunks", type=int, nargs="+", default=[512, 7, 1])
    ap.add_argument("--kv", default="f32")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--long", type=int, default=0, help="also a random-token prompt of this length")
    ap.add_argument("--bin", default=str(ROOT / "submodules/llama.cpp/build-cpu/bin/llama_logits"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--hf-dtype", default="float32", help="bfloat16 + --device-map auto for the 84B on GPUs")
    ap.add_argument("--device-map", default=None)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    kw = {"device_map": args.device_map} if args.device_map else {}
    model = AutoModelForCausalLM.from_pretrained(args.hf, trust_remote_code=True, dtype=getattr(torch, args.hf_dtype),
                                                 **kw).eval()
    tok = AutoTokenizer.from_pretrained(args.hf)
    prompts = [tok(p).input_ids for p in PROMPTS[: args.prompts]]
    if args.long:
        g = torch.Generator().manual_seed(1)
        prompts.append([1] + torch.randint(100, model.config.vocab_size, (args.long - 1,), generator=g).tolist())

    results = []
    for pi, ids in enumerate(prompts):
        with torch.no_grad():
            full = ids
            if args.gen:
                out = model.generate(input_ids=torch.tensor([ids], device=model.device), max_new_tokens=args.gen, do_sample=False,
                                     use_cache=True, attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=model.device))
                full = out[0].tolist()
            ref = model(input_ids=torch.tensor([full], device=model.device), use_cache=False).logits[0].float().cpu().numpy()
        hf_gen = full[len(ids):]
        row = {"prompt": pi, "n_prompt": len(ids), "n_total": len(full)}
        for c in args.chunks:
            got, _ = run_llama(args.bin, args.gguf, full, c, 0, args.kv, args.threads)
            row[f"chunk{c}"] = compare(ref, got)
        if args.gen:
            _, gen = run_llama(args.bin, args.gguf, ids, 512, args.gen, args.kv, args.threads)
            gen = gen.tolist()
            same = next((i for i, (a, b) in enumerate(zip(gen, hf_gen)) if a != b), len(hf_gen))
            row["greedy_match_prefix"] = same
            row["greedy_n"] = len(hf_gen)
        results.append(row)
        print(json.dumps(row), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
